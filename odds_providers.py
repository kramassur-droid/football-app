"""Pluggable odds providers with sequential fallback.

Goal: use one provider until its free quota is exhausted, then automatically
fall to the next in priority order — never querying all at once. Each provider
maps one of our league codes to its own league id and returns fixtures + 1X2
odds normalised to:
    {home, away, home_raw, away_raw, commence_time, odds: {home, draw, away}}

Per-provider quota/exhaustion and a short response cache are persisted to disk
so a Railway Free-plan sleep doesn't reset them or re-spend credits.

Adding a provider = implement a Provider subclass (league_id + fetch) and list
it in PROVIDER_CLASSES in priority order. It activates once its API key env var
is set.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Dict, List, Optional

import requests

from data_loader import LEAGUES
from odds_client import TEAM_ALIASES

STATE_PATH = Path(__file__).parent / 'cache' / 'odds_state.json'
CACHE_TTL = float(os.getenv('ODDS_CACHE_TTL_SECONDS', '43200'))      # 12h
EXHAUST_HOURS = float(os.getenv('ODDS_EXHAUST_HOURS', '24'))          # cool-off when a provider is out


def _norm(name: str) -> str:
    return TEAM_ALIASES.get(name, name)


class ProviderExhausted(Exception):
    """Raised when a provider reports it is out of quota (HTTP 401/403 or remaining<=0)."""


class RateLimited(Exception):
    """Transient per-second/burst rate limit (HTTP 429): back off briefly,
    do NOT mark the provider exhausted."""


class Provider:
    name = 'base'
    env_key: Optional[str] = None

    def __init__(self):
        self.remaining: Optional[int] = None

    @property
    def api_key(self) -> Optional[str]:
        if not self.env_key:
            return None
        return (os.getenv(self.env_key) or '').strip() or None

    @property
    def configured(self) -> bool:
        return bool(self.api_key)

    def league_id(self, code: str):
        return None

    def covers(self, code: str) -> bool:
        return self.league_id(code) is not None

    def fetch(self, code: str) -> List[Dict]:
        raise NotImplementedError

    def raw_fetch(self, code: str):
        """Return the provider's unparsed response for one league, for live
        schema inspection via /api/raw. Overridden where implemented."""
        return {'note': 'raw_fetch not implemented'}


class TheOddsAPIProvider(Provider):
    """the-odds-api.com — best UK/EU bookmaker coverage. Credits = regions x markets,
    so we default to a single region to halve the cost per call."""
    name = 'the_odds_api'
    env_key = 'ODDS_API_KEY'
    BASE = 'https://api.the-odds-api.com/v4'

    def league_id(self, code: str):
        return LEAGUES.get(code, {}).get('odds_key')

    def fetch(self, code: str) -> List[Dict]:
        sport = self.league_id(code)
        if not sport:
            return []
        regions = os.getenv('ODDS_API_REGIONS', 'uk')
        r = requests.get(f"{self.BASE}/sports/{sport}/odds", timeout=20, params={
            'apiKey': self.api_key, 'regions': regions, 'markets': 'h2h',
            'oddsFormat': 'decimal', 'dateFormat': 'iso',
        })
        rem = r.headers.get('x-requests-remaining')
        if rem is not None:
            try:
                self.remaining = int(float(rem))
            except ValueError:
                pass
        if r.status_code in (401, 429):
            raise ProviderExhausted(f"the_odds_api HTTP {r.status_code}")
        if r.status_code == 404:
            return []  # league has no imminent fixtures
        r.raise_for_status()

        out = []
        for event in r.json():
            best = {'home': None, 'draw': None, 'away': None}
            for bk in event.get('bookmakers', []):
                for m in bk.get('markets', []):
                    if m.get('key') != 'h2h':
                        continue
                    for o in m.get('outcomes', []):
                        nm, pr = o.get('name'), o.get('price')
                        key = ('home' if nm == event['home_team'] else
                               'away' if nm == event['away_team'] else
                               'draw' if nm == 'Draw' else None)
                        if key and (best[key] is None or pr > best[key]):
                            best[key] = pr
            out.append({
                'home': _norm(event['home_team']), 'away': _norm(event['away_team']),
                'home_raw': event['home_team'], 'away_raw': event['away_team'],
                'commence_time': event['commence_time'], 'odds': best,
            })
        return out



# API-Football league ids (api-sports.io v3). Verify/adjust any that return no
# fixtures via the live /api/providers + /api/fixtures check.
APIFOOTBALL_LEAGUE_IDS = {
    'E0': 39, 'E1': 40, 'E2': 41, 'E3': 42, 'SC0': 179,
    'SP1': 140, 'SP2': 141, 'D1': 78, 'D2': 79, 'I1': 135, 'I2': 136,
    'F1': 61, 'F2': 62, 'N1': 88, 'B1': 144, 'P1': 94, 'T1': 203, 'G1': 197,
    'USA': 253, 'BRA': 71, 'ARG': 128, 'MEX': 262, 'JPN': 98,
    'SWE': 113, 'NOR': 103, 'DNK': 119, 'AUT': 218, 'SUI': 207,
    'POL': 106, 'IRL': 357,
}

# A few name fixes specific to API-Football spellings (merged over TEAM_ALIASES).
APIFOOTBALL_ALIASES = {
    'Bayern München': 'Bayern Munich', 'Borussia Mönchengladbach': "M'gladbach",
    'FC Koln': 'FC Koln', '1. FC Köln': 'FC Koln', 'Köln': 'FC Koln',
    'Paris Saint Germain': 'Paris SG', 'Paris Saint-Germain': 'Paris SG',
    'Atletico Madrid': 'Ath Madrid', 'Athletic Club': 'Ath Bilbao',
    'Inter': 'Inter', 'AC Milan': 'Milan', 'Nottingham Forest': "Nott'm Forest",
}


def _norm_af(name: str) -> str:
    return APIFOOTBALL_ALIASES.get(name) or TEAM_ALIASES.get(name, name)


class ApiFootballProvider(Provider):
    """api-football.com (API-Sports v3). Free tier: 100 requests/day, all
    endpoints. Fixtures via /fixtures?next=, odds (Match Winner) via /odds."""
    name = 'api_football'
    env_key = 'APIFOOTBALL_KEY'
    BASE = 'https://v3.football.api-sports.io'
    NEXT = 20  # upcoming fixtures to pull per league

    def league_id(self, code: str):
        return APIFOOTBALL_LEAGUE_IDS.get(code)

    def _get(self, path: str, params: Dict) -> Dict:
        r = requests.get(f"{self.BASE}{path}", timeout=20,
                         headers={'x-apisports-key': self.api_key}, params=params)
        rem = r.headers.get('x-ratelimit-requests-remaining')
        if rem is not None:
            try:
                self.remaining = int(float(rem))
            except ValueError:
                pass
        if r.status_code in (429,):
            raise ProviderExhausted("api_football HTTP 429")
        r.raise_for_status()
        data = r.json()
        errs = data.get('errors') or {}
        # api-sports returns errors as dict (or list); a daily-limit hit shows here
        text = str(errs).lower()
        if errs and ('limit' in text or 'quota' in text or 'rate' in text):
            raise ProviderExhausted(f"api_football: {errs}")
        return data

    def fetch(self, code: str) -> List[Dict]:
        lid = self.league_id(code)
        if not lid:
            return []
        fx = self._get('/fixtures', {'league': lid, 'next': self.NEXT, 'timezone': 'UTC'})
        resp = fx.get('response') or []
        if not resp:
            return []
        season = None
        for it in resp:
            season = (it.get('league') or {}).get('season')
            if season:
                break

        # odds (Match Winner = bet id 1) keyed by fixture id; best price per outcome
        odds_by_fx: Dict[int, Dict] = {}
        if season is not None:
            try:
                od = self._get('/odds', {'league': lid, 'season': season, 'bet': 1})
                for item in od.get('response') or []:
                    fid = (item.get('fixture') or {}).get('id')
                    if fid is None:
                        continue
                    best = {'home': None, 'draw': None, 'away': None}
                    for bk in item.get('bookmakers') or []:
                        for bet in bk.get('bets') or []:
                            if str(bet.get('id')) != '1':
                                continue
                            for v in bet.get('values') or []:
                                val = str(v.get('value', '')).lower()
                                key = ('home' if val == 'home' else
                                       'away' if val == 'away' else
                                       'draw' if val == 'draw' else None)
                                if not key:
                                    continue
                                try:
                                    price = float(v.get('odd'))
                                except (TypeError, ValueError):
                                    continue
                                if best[key] is None or price > best[key]:
                                    best[key] = price
                    odds_by_fx[fid] = best
            except ProviderExhausted:
                raise
            except Exception as e:
                print(f"api_football odds error {code}: {e}")

        out = []
        for it in resp:
            fid = (it.get('fixture') or {}).get('id')
            when = (it.get('fixture') or {}).get('date')
            teams = it.get('teams') or {}
            hraw = (teams.get('home') or {}).get('name')
            araw = (teams.get('away') or {}).get('name')
            if not (hraw and araw and when):
                continue
            out.append({
                'home': _norm_af(hraw), 'away': _norm_af(araw),
                'home_raw': hraw, 'away_raw': araw,
                'commence_time': when,
                'odds': odds_by_fx.get(fid, {'home': None, 'draw': None, 'away': None}),
            })
        return out



def _american_to_decimal(a):
    try:
        a = float(a)
    except (TypeError, ValueError):
        return None
    if a == 0:
        return None
    return round((a / 100.0) + 1, 3) if a > 0 else round((100.0 / abs(a)) + 1, 3)


class SharpApiProvider(Provider):
    """sharpapi.io — generous free tier but US-leaning; soccer UK/EU coverage
    unverified. Inert until its live schema is confirmed via /api/raw."""
    name = 'sharpapi'
    env_key = 'SHARPAPI_KEY'
    BASE = 'https://api.sharpapi.io/api/v1'

    def league_id(self, code):
        return None  # enable once soccer league/EPL coverage is confirmed live

    def raw_fetch(self, code):
        r = requests.get(f"{self.BASE}/events", timeout=20,
                         headers={'X-API-Key': self.api_key},
                         params={'sport': 'soccer'})
        return {'status': r.status_code, 'body': r.json() if r.ok else r.text[:2000]}

    def fetch(self, code):
        return []


class TheRundownProvider(Provider):
    """therundown.io API v2. Per-date events endpoint; soccer split by sport_id.
    Moneyline odds may be American -> converted to decimal."""
    name = 'therundown'
    env_key = 'THERUNDOWN_KEY'
    BASE = 'https://therundown.io/api/v2'
    SPORT = {'USA': 10, 'E0': 11, 'F1': 12, 'D1': 13, 'SP1': 14, 'I1': 15, 'JPN': 19, 'MEX': 34}

    def league_id(self, code):
        return self.SPORT.get(code)

    def _call_date(self, sid, date):
        for attempt in range(2):
            r = requests.get(f"{self.BASE}/sports/{sid}/events/{date}", timeout=20,
                             headers={'X-TheRundown-Key': self.api_key},
                             params={'market_ids': '1', 'odds_format': 'decimal', 'hide_closed': 'true'})
            rem = r.headers.get('x-ratelimit-remaining') or r.headers.get('X-RateLimit-Remaining')
            if rem is not None:
                try:
                    self.remaining = int(float(rem))
                except ValueError:
                    pass
            if r.status_code == 429:
                if attempt == 0:
                    try:
                        wait = float(r.headers.get('Retry-After', '1'))
                    except ValueError:
                        wait = 1.0
                    time.sleep(min(max(wait, 0.5), 2.0))
                    continue
                raise RateLimited("therundown HTTP 429")
            if r.status_code in (401, 403):
                raise ProviderExhausted(f"therundown HTTP {r.status_code}")
            r.raise_for_status()
            return r.json()
        raise RateLimited("therundown HTTP 429")

    def raw_fetch(self, code):
        import datetime as dt
        sid = self.league_id(code)
        if not sid:
            return {'note': 'league not covered by TheRundown'}
        return self._call_date(sid, dt.date.today().isoformat())

    def covers(self, code):
        return self.league_id(code) is not None

    def fetch(self, code):
        import datetime as dt
        sid = self.league_id(code)
        if not sid:
            return []
        out = []
        for i in range(0, 7):
            date = (dt.date.today() + dt.timedelta(days=i)).isoformat()
            try:
                data = self._call_date(sid, date)
            except ProviderExhausted:
                raise
            except RateLimited:
                break  # keep what we have; don't penalise the provider
            except Exception:
                continue
            if i < 6:
                time.sleep(0.2)  # stay under the per-second burst limit
            for ev in (data.get('events') or []):
                teams = ev.get('teams_normalized') or ev.get('teams') or []
                hraw = araw = None
                for t in teams:
                    if t.get('is_home'):
                        hraw = t.get('name') or t.get('mascot')
                    if t.get('is_away'):
                        araw = t.get('name') or t.get('mascot')
                when = ev.get('event_date') or ev.get('date_event')
                if not (hraw and araw and when):
                    continue
                # v2 moneyline: markets[market_id=1] -> participants -> lines -> prices{affiliate}
                best = {'home': None, 'draw': None, 'away': None}
                for mkt in ev.get('markets') or []:
                    if str(mkt.get('market_id')) != '1' and mkt.get('name') != 'moneyline':
                        continue
                    for part in mkt.get('participants') or []:
                        pname = part.get('name')
                        side = ('home' if pname == hraw else
                                'away' if pname == araw else 'draw')
                        pbest = None
                        for ln in part.get('lines') or []:
                            for pr in (ln.get('prices') or {}).values():
                                try:
                                    val = float(pr.get('price'))
                                except (TypeError, ValueError):
                                    continue
                                if val <= 1.0:  # decimal must be >1; 0.0001 = off the board
                                    continue
                                if pbest is None or val > pbest:
                                    pbest = val
                        if pbest is not None and (best[side] is None or pbest > best[side]):
                            best[side] = pbest
                out.append({'home': _norm(hraw), 'away': _norm(araw),
                            'home_raw': hraw, 'away_raw': araw,
                            'commence_time': when, 'odds': best})
        return out


class SportsGameOddsProvider(Provider):
    """sportsgameodds.com API v2. Free Amateur tier covers ~8 leagues."""
    name = 'sportsgameodds'
    env_key = 'SGO_KEY'
    BASE = 'https://api.sportsgameodds.com/v2'
    LEAGUES_MAP = {'E0': 'EPL', 'SP1': 'LA_LIGA', 'D1': 'BUNDESLIGA', 'I1': 'SERIE_A',
                   'F1': 'LIGUE_1', 'USA': 'MLS', 'N1': 'EREDIVISIE', 'P1': 'PRIMEIRA_LIGA'}

    def league_id(self, code):
        return self.LEAGUES_MAP.get(code)

    def _call(self, code):
        import datetime as dt
        lid = self.league_id(code)
        now = dt.datetime.now(dt.timezone.utc)
        r = requests.get(f"{self.BASE}/events", timeout=20,
                         headers={'X-Api-Key': self.api_key},
                         params={'leagueID': lid, 'startsAfter': now.isoformat(),
                                 'startsBefore': (now + dt.timedelta(days=10)).isoformat(),
                                 'oddsAvailable': 'true', 'limit': 50})
        rem = r.headers.get('x-ratelimit-remaining-month') or r.headers.get('X-RateLimit-Remaining')
        if rem is not None:
            try:
                self.remaining = int(float(rem))
            except ValueError:
                pass
        if r.status_code in (401, 403, 429):
            raise ProviderExhausted(f"sgo HTTP {r.status_code}")
        r.raise_for_status()
        return r.json()

    def raw_fetch(self, code):
        if not self.league_id(code):
            return {'note': 'league not covered by SportsGameOdds free tier'}
        return self._call(code)

    def fetch(self, code):
        if not self.league_id(code):
            return []
        data = self._call(code)
        events = data.get('data') or data.get('events') or []
        out = []
        for ev in events:
            teams = ev.get('teams') or {}
            h = teams.get('home') or {}
            a = teams.get('away') or {}
            hraw = (h.get('names') or {}).get('long') or h.get('name')
            araw = (a.get('names') or {}).get('long') or a.get('name')
            when = (ev.get('status') or {}).get('startsAt') or ev.get('startsAt')
            if not (hraw and araw and when):
                continue
            best = {'home': None, 'draw': None, 'away': None}
            odds = ev.get('odds') or {}
            if isinstance(odds, dict):
                for oid, od in odds.items():
                    oidl = str(oid).lower()
                    if '-ml-' not in oidl and 'moneyline' not in oidl:
                        continue
                    side = ('home' if oidl.endswith('home') else 'away' if oidl.endswith('away')
                            else 'draw' if oidl.endswith('draw') else None)
                    if not side or not isinstance(od, dict):
                        continue
                    price = od.get('odds') or od.get('decimalOdds') or od.get('price')
                    try:
                        price = float(price)
                    except (TypeError, ValueError):
                        price = None
                    if price and (best[side] is None or price > best[side]):
                        best[side] = price
            out.append({'home': _norm(hraw), 'away': _norm(araw),
                        'home_raw': hraw, 'away_raw': araw,
                        'commence_time': when, 'odds': best})
        return out


class OddsPapiProvider(Provider):
    """oddspapi.io API v4. Soccer 1X2 = marketId 101 (101/102/103 = H/D/A).
    Resolves each league's tournamentId live from /v4/tournaments, then fetches
    upcoming fixtures (statusId=0) and per-fixture odds."""
    name = 'oddspapi'
    env_key = 'ODDSPAPI_KEY'
    BASE = 'https://api.oddspapi.io/v4'
    SPORT_ID = 10
    MKT_1X2 = '101'
    OUTCOMES = {'101': 'home', '102': 'draw', '103': 'away'}
    MAX_ODDS_CALLS = 12  # bound per-fixture odds calls (free tier = 250/mo)
    # our code -> (category keyword, tournament-name keyword) to locate the id
    TOURNAMENTS = {
        'E0': ('england', 'premier league'), 'E1': ('england', 'championship'),
        'E2': ('england', 'league one'), 'E3': ('england', 'league two'),
        'SC0': ('scotland', 'premiership'),
        'SP1': ('spain', 'laliga'), 'SP2': ('spain', 'laliga2'),
        'D1': ('germany', 'bundesliga'), 'D2': ('germany', '2. bundesliga'),
        'I1': ('italy', 'serie a'), 'I2': ('italy', 'serie b'),
        'F1': ('france', 'ligue 1'), 'F2': ('france', 'ligue 2'),
        'N1': ('netherlands', 'eredivisie'), 'B1': ('belgium', 'pro league'),
        'P1': ('portugal', 'primeira'), 'T1': ('turkey', 'super lig'),
        'G1': ('greece', 'super league'), 'USA': ('usa', 'mls'),
        'BRA': ('brazil', 'serie a'), 'ARG': ('argentina', 'liga profesional'),
        'MEX': ('mexico', 'liga mx'), 'JPN': ('japan', 'j1'),
        'SWE': ('sweden', 'allsvenskan'), 'NOR': ('norway', 'eliteserien'),
        'DNK': ('denmark', 'superliga'), 'AUT': ('austria', 'bundesliga'),
        'SUI': ('switzerland', 'super league'), 'POL': ('poland', 'ekstraklasa'),
        'IRL': ('ireland', 'premier division'),
    }

    def __init__(self):
        super().__init__()
        self._tid_cache = {}

    def league_id(self, code):
        return self.TOURNAMENTS.get(code)

    def _get(self, path, params, _retry=True):
        p = dict(params)
        p['apiKey'] = self.api_key
        r = requests.get(f"{self.BASE}{path}", timeout=25, params=p)
        rem = r.headers.get('x-ratelimit-remaining') or r.headers.get('X-RateLimit-Remaining')
        if rem is not None:
            try:
                self.remaining = int(float(rem))
            except ValueError:
                pass
        if r.status_code == 429:
            # Burst rate-limit, not quota exhaustion: back off once, then treat
            # as transient so the whole provider is NOT benched for 24h.
            if _retry:
                try:
                    time.sleep(min(5.0, float(r.headers.get('Retry-After') or 1.0)))
                except ValueError:
                    time.sleep(1.0)
                return self._get(path, params, _retry=False)
            raise RateLimited("oddspapi HTTP 429")
        if r.status_code in (401, 403):
            raise ProviderExhausted(f"oddspapi HTTP {r.status_code}")
        r.raise_for_status()
        return r.json()

    @staticmethod
    def _as_list(data):
        if isinstance(data, list):
            return data
        if isinstance(data, dict):
            for k in ('data', 'tournaments', 'fixtures', 'results'):
                if isinstance(data.get(k), list):
                    return data[k]
        return []

    def _tournament_id(self, code):
        if code in self._tid_cache:
            return self._tid_cache[code]
        want = self.TOURNAMENTS.get(code)
        if not want:
            return None
        cat_kw, name_kw = want
        tours = self._as_list(self._get('/tournaments', {'sportId': self.SPORT_ID}))
        best = None
        for t in tours:
            cn = str(t.get('categoryName', '')).lower()
            tn = str(t.get('tournamentName', '')).lower()
            ts = str(t.get('tournamentSlug', '')).lower()
            if cat_kw in cn and (name_kw in tn or name_kw.replace(' ', '') in ts.replace('-', '')):
                score = (t.get('futureFixtures') or 0) + (t.get('upcomingFixtures') or 0)
                if best is None or score > best[1]:
                    best = (t.get('tournamentId'), score)
        tid = best[0] if best else None
        self._tid_cache[code] = tid
        return tid

    def _parse_odds(self, od):
        best = {'home': None, 'draw': None, 'away': None}
        rec = od[0] if isinstance(od, list) and od else od
        bo = rec.get('bookmakerOdds') if isinstance(rec, dict) else None
        if not isinstance(bo, dict):
            return best
        for bkv in bo.values():
            m = ((bkv or {}).get('markets') or {}).get(self.MKT_1X2) or {}
            outs = m.get('outcomes') or {}
            for oid, side in self.OUTCOMES.items():
                players = (outs.get(oid) or {}).get('players') or {}
                try:
                    pr = float((players.get('0') or {}).get('price'))
                except (TypeError, ValueError):
                    continue
                if pr > 1.0 and (best[side] is None or pr > best[side]):
                    best[side] = pr
        return best

    def fetch(self, code):
        import datetime as dt
        tid = self._tournament_id(code)
        if not tid:
            return []
        now = dt.datetime.now(dt.timezone.utc)
        fx = self._as_list(self._get('/fixtures', {
            'tournamentId': tid, 'statusId': 0,
            'from': now.strftime('%Y-%m-%dT%H:%M:%SZ'),
            'to': (now + dt.timedelta(days=7)).strftime('%Y-%m-%dT%H:%M:%SZ')}))
        out = []
        for i, f in enumerate(fx[:self.MAX_ODDS_CALLS]):
            hraw = f.get('participant1Name')
            araw = f.get('participant2Name')
            when = f.get('startTime')
            fid = f.get('fixtureId')
            if not (hraw and araw and when and fid):
                continue
            best = {'home': None, 'draw': None, 'away': None}
            try:
                if i:
                    time.sleep(0.15)  # space odds calls to avoid burst 429s
                best = self._parse_odds(self._get('/odds', {'fixtureId': fid, 'oddsFormat': 'decimal'}))
            except ProviderExhausted:
                raise
            except RateLimited:
                # keep fixtures gathered so far, stop hitting odds this round
                out.append({'home': _norm(hraw), 'away': _norm(araw),
                            'home_raw': hraw, 'away_raw': araw,
                            'commence_time': when, 'odds': best})
                break
            except Exception:
                pass
            out.append({'home': _norm(hraw), 'away': _norm(araw),
                        'home_raw': hraw, 'away_raw': araw,
                        'commence_time': when, 'odds': best})
        return out

    def raw_fetch(self, code):
        tid = self._tournament_id(code) if self.league_id(code) else None
        if not tid:
            return {'tournament_id': None,
                    'tournaments': self._get('/tournaments', {'sportId': self.SPORT_ID})}
        return {'tournament_id': tid,
                'fixtures': self._get('/fixtures', {'tournamentId': tid, 'statusId': 0})}


# Priority order. Add API-Football, SharpAPI, TheRundown, SportsGameOdds, OddsPapi
# here as their adapters are implemented and tested with a real key.
# NOTE: API-Football's FREE tier only serves previous-season data (no current
# fixtures), so ApiFootballProvider is kept defined but left OUT of the live
# chain. Re-add it here if the API-Football plan is ever upgraded.
# NOTE: SharpApiProvider is US-sports only (no soccer/EPL), so it's excluded
# from the live chain; class kept for reference.
PROVIDER_CLASSES = [TheRundownProvider, TheOddsAPIProvider,
                    SportsGameOddsProvider, OddsPapiProvider]


class OddsManager:
    """Tries providers in order, skipping any that are out of quota, and caches
    results to disk so repeated loads / Free-plan sleeps don't re-spend credits."""

    def __init__(self):
        self.providers = [cls() for cls in PROVIDER_CLASSES]
        self._state: Optional[Dict] = None

    # --- persisted state ---
    def _load(self) -> Dict:
        if self._state is None:
            try:
                self._state = json.loads(STATE_PATH.read_text())
            except Exception:
                self._state = {}
            self._state.setdefault('cache', {})
            self._state.setdefault('providers', {})
        return self._state

    def _save(self):
        try:
            STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
            STATE_PATH.write_text(json.dumps(self._state))
        except Exception as e:
            print(f"odds state save failed: {e}")

    # --- quota bookkeeping ---
    def _exhausted(self, name: str) -> bool:
        return self._load()['providers'].get(name, {}).get('exhausted_until', 0) > time.time()

    def _mark_exhausted(self, name: str):
        st = self._load()
        st['providers'].setdefault(name, {})['exhausted_until'] = time.time() + EXHAUST_HOURS * 3600
        self._save()

    def _note_remaining(self, p: Provider):
        if p.remaining is None:
            return
        st = self._load()
        info = st['providers'].setdefault(p.name, {})
        info['remaining'] = p.remaining
        if p.remaining <= 0:
            info['exhausted_until'] = time.time() + EXHAUST_HOURS * 3600
        self._save()

    @property
    def is_configured(self) -> bool:
        return any(p.configured for p in self.providers)

    def fixtures_for_league(self, code: str) -> List[Dict]:
        st = self._load()
        hit = st['cache'].get(code)
        if hit and (time.time() - hit.get('ts', 0)) < CACHE_TTL:
            return hit.get('fixtures', [])
        for p in self.providers:
            if not p.configured or not p.covers(code) or self._exhausted(p.name):
                continue
            try:
                data = p.fetch(code)
            except ProviderExhausted:
                self._mark_exhausted(p.name)
                continue
            except Exception as e:
                print(f"provider {p.name} error for {code}: {e}")
                continue
            self._note_remaining(p)
            st = self._load()
            st['cache'][code] = {'ts': time.time(), 'fixtures': data, 'via': p.name}
            self._save()
            return data
        return []

    def status(self) -> List[Dict]:
        st = self._load()
        return [{
            'name': p.name,
            'configured': p.configured,
            'remaining': st['providers'].get(p.name, {}).get('remaining'),
            'exhausted': self._exhausted(p.name),
            'resets_at': (st['providers'].get(p.name, {}).get('exhausted_until')
                          if self._exhausted(p.name) else None),
        } for p in self.providers]

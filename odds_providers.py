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
    """Raised when a provider reports it is out of quota (HTTP 401/429 or remaining<=0)."""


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


# Priority order. Add API-Football, SharpAPI, TheRundown, SportsGameOdds, OddsPapi
# here as their adapters are implemented and tested with a real key.
PROVIDER_CLASSES = [ApiFootballProvider, TheOddsAPIProvider]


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
        } for p in self.providers]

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


# Priority order. Add API-Football, SharpAPI, TheRundown, SportsGameOdds, OddsPapi
# here as their adapters are implemented and tested with a real key.
PROVIDER_CLASSES = [TheOddsAPIProvider]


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

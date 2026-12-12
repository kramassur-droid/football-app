"""FastAPI backend for the football predictor PWA.

Endpoints:
  GET /api/leagues                 -> list available leagues with trained models
  GET /api/fixtures?league=E0      -> upcoming fixtures with odds + predictions
  GET /api/predict/{league}/{home}/{away}  -> single match prediction
  GET /api/teams/{league}          -> list teams known to the model
  GET /api/candidates?leagues=all  -> flat market list across leagues (Builder)
  GET /api/standings/{league}      -> current-season table
  GET /api/rankings/{league}       -> model power ranking

Static files:
  /                                -> serves static/index.html (the PWA)
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse

from predictor import PoissonPredictor
from data_loader import LEAGUES
from odds_providers import OddsManager
from acca_builder import propose_accas, _extract_markets

BASE = Path(__file__).parent
MODELS_DIR = BASE / 'models'
STATIC_DIR = BASE / 'static'

app = FastAPI(title="Football Predictor API")
app.add_middleware(CORSMiddleware, allow_origins=["*"],
                   allow_methods=["*"], allow_headers=["*"])

odds = OddsManager()

# Lazy-loaded model cache: {league_code: PoissonPredictor}
_model_cache: Dict[str, PoissonPredictor] = {}


def get_model(league: str) -> PoissonPredictor:
    if league in _model_cache:
        return _model_cache[league]
    path = MODELS_DIR / f"{league}.pkl"
    if not path.exists():
        raise HTTPException(404, f"No trained model for league '{league}'. Run train.py first.")
    m = PoissonPredictor.load(str(path))
    _model_cache[league] = m
    return m


@app.get("/api/leagues")
def leagues():
    """Leagues with a trained model available."""
    out = []
    for code, info in LEAGUES.items():
        if (MODELS_DIR / f"{code}.pkl").exists():
            out.append({'code': code, 'name': info['name'],
                        'odds_key': info.get('odds_key'),
                        'group': info.get('group', 'Other'),
                        'live': bool(info.get('odds_key'))})
    return {'leagues': out, 'odds_configured': odds.is_configured}


@app.get("/api/teams/{league}")
def teams(league: str):
    return {'league': league, 'teams': get_model(league).known_teams()}


@app.get("/api/predict/{league}/{home}/{away}")
def predict(league: str, home: str, away: str,
            odds_h: Optional[float] = None, odds_d: Optional[float] = None,
            odds_a: Optional[float] = None):
    model = get_model(league)
    try:
        pred = model.predict_match(home, away)
    except ValueError as e:
        raise HTTPException(400, str(e))

    if odds_h and odds_d and odds_a:
        pred['value_bets'] = model.value_bets(home, away,
                                              {'home': odds_h, 'draw': odds_d, 'away': odds_a})
    pred['form'] = {'home': model.team_form(home), 'away': model.team_form(away)}
    pred['h2h'] = model.head_to_head(home, away)
    return pred


@app.get("/api/fixtures")
def fixtures(league: str):
    """Upcoming fixtures in a league, each with prediction + value bet analysis."""
    if league not in LEAGUES:
        raise HTTPException(404, f"Unknown league '{league}'")
    if not odds.is_configured:
        raise HTTPException(503, "No odds provider configured on server")

    model = get_model(league)
    raw = odds.fixtures_for_league(league)

    out = []
    for fx in raw:
        item = {
            'home': fx['home'], 'away': fx['away'],
            'commence_time': fx['commence_time'],
            'odds': fx['odds'],
            'home_raw': fx['home_raw'], 'away_raw': fx['away_raw'],
        }
        try:
            # allow_unknown=True -> promoted / newly-added sides get a
            # conservative estimate (flagged) rather than erroring out.
            pred = model.predict_match(fx['home'], fx['away'], allow_unknown=True)
            item['prediction'] = pred
            if pred.get('estimated'):
                item['estimated'] = True
                item['unknown_teams'] = pred.get('unknown_teams', [])
            if all(fx['odds'].get(k) for k in ('home', 'draw', 'away')):
                item['value_bets'] = model.value_bets(
                    fx['home'], fx['away'], fx['odds'], allow_unknown=True)
            item['form'] = {'home': model.team_form(fx['home']),
                            'away': model.team_form(fx['away'])}
            item['h2h'] = model.head_to_head(fx['home'], fx['away'])
        except Exception as e:
            item['error'] = str(e)
        out.append(item)

    # Sort by kickoff time
    out.sort(key=lambda x: x['commence_time'])
    return {'league': league, 'league_name': LEAGUES[league]['name'], 'fixtures': out}


@app.get("/api/accas/{league}")
def accas(league: str, max_legs: int = 5, days: int = 3, target_legs: Optional[int] = None):
    """Propose three accas (safe, value, max-odds-safe) for upcoming fixtures.

    Parameters:
        max_legs: cap on legs per acca (default 5)
        days: only consider fixtures kicking off within the next N days (default 3)
        target_legs: if provided, try to build exactly this many legs per acca
    """
    if league not in LEAGUES:
        raise HTTPException(404, f"Unknown league '{league}'")
    if not odds.is_configured:
        raise HTTPException(503, "No odds provider configured on server")

    from datetime import datetime, timezone, timedelta
    now = datetime.now(timezone.utc)
    cutoff = now + timedelta(days=days)

    model = get_model(league)
    raw = odds.fixtures_for_league(league)

    enriched = []
    for fx in raw:
        # Filter by time window
        try:
            kickoff = datetime.fromisoformat(fx['commence_time'].replace('Z', '+00:00'))
        except (ValueError, KeyError):
            continue
        if kickoff < now or kickoff > cutoff:
            continue

        try:
            pred = model.predict_match(fx['home'], fx['away'])
        except ValueError:
            continue  # skip unknown teams
        enriched.append({
            'home': fx['home'],
            'away': fx['away'],
            'commence_time': fx['commence_time'],
            'odds': fx['odds'],
            'prediction': pred,
        })

    if not enriched:
        return {'league': league, 'league_name': LEAGUES[league]['name'],
                'accas': None, 'fixtures_considered': 0, 'days': days,
                'message': f'No upcoming fixtures in the next {days} day(s) with known teams.'}

    proposals = propose_accas(enriched, max_legs=max_legs, target_legs=target_legs)
    return {
        'league': league,
        'league_name': LEAGUES[league]['name'],
        'fixtures_considered': len(enriched),
        'days': days,
        'target_legs': target_legs,
        'accas': proposals,
    }


@app.get("/api/candidates")
def candidates(leagues: str = "all", days: int = 7):
    """Flat list of every candidate bet (market) across one or more leagues,
    for the Builder to filter and assemble client-side.

    Parameters:
        leagues: "all", or a comma-separated list of league codes (e.g. "E0,SP1").
        days:    only fixtures kicking off within the next N days (default 7).

    Each candidate carries league, match, kickoff, market, model probability,
    odds (real bookmaker price for 1X2; model-derived fair price for O/U & BTTS,
    flagged via odds_source), and edge. Odds responses are cached server-side,
    so repeated Builder runs don't spend extra Odds-API quota.
    """
    if not odds.is_configured:
        raise HTTPException(503, "No odds provider configured on server")

    if leagues.strip().lower() == "all":
        codes = [c for c in LEAGUES if (MODELS_DIR / f"{c}.pkl").exists()]
    else:
        codes = [c.strip() for c in leagues.split(",")
                 if c.strip() in LEAGUES and (MODELS_DIR / f"{c.strip()}.pkl").exists()]

    from datetime import datetime, timezone, timedelta
    now = datetime.now(timezone.utc)
    cutoff = now + timedelta(days=days)

    out = []
    considered = 0
    for code in codes:
        if not LEAGUES[code].get('odds_key'):
            continue
        try:
            model = get_model(code)
        except HTTPException:
            continue
        raw = odds.fixtures_for_league(code)
        for fx in raw:
            try:
                kickoff = datetime.fromisoformat(fx['commence_time'].replace('Z', '+00:00'))
            except (ValueError, KeyError):
                continue
            if kickoff < now or kickoff > cutoff:
                continue
            try:
                pred = model.predict_match(fx['home'], fx['away'], allow_unknown=True)
            except Exception:
                continue
            considered += 1
            bundle = {'home': fx['home'], 'away': fx['away'],
                      'commence_time': fx['commence_time'],
                      'odds': fx.get('odds') or {}, 'prediction': pred}
            for m in _extract_markets(bundle):
                m['league'] = code
                m['league_name'] = LEAGUES[code]['name']
                m['estimated'] = bool(pred.get('estimated'))
                out.append(m)

    out.sort(key=lambda x: x['commence_time'])
    return {'leagues': codes, 'days': days,
            'fixtures_considered': considered,
            'count': len(out), 'candidates': out}


@app.get("/api/standings/{league}")
def standings(league: str):
    """Current-season league table, computed from stored results."""
    model = get_model(league)
    data = model.standings()
    return {'league': league,
            'league_name': LEAGUES.get(league, {}).get('name', league),
            **data}


@app.get("/api/rankings/{league}")
def rankings(league: str):
    """Model-based power ranking (team strength) for a league."""
    model = get_model(league)
    return {'league': league,
            'league_name': LEAGUES.get(league, {}).get('name', league),
            'ranks': model.rankings()}


# --- Static / PWA ---
if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/")
    def root():
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/manifest.json")
    def manifest():
        return FileResponse(STATIC_DIR / "manifest.json")

    @app.get("/sw.js")
    def service_worker():
        return FileResponse(STATIC_DIR / "sw.js", media_type="application/javascript")


@app.get("/api/health")
def health():
    return {'ok': True, 'models_loaded': len(_model_cache),
            'odds_configured': odds.is_configured}


@app.get("/api/reset")
def reset_state():
    """Clear the odds cache + provider quota/exhaustion state (e.g. after a
    transient rate-limit wrongly flagged a provider). Data is re-fetchable."""
    from odds_providers import STATE_PATH
    try:
        if STATE_PATH.exists():
            STATE_PATH.unlink()
    except Exception as e:
        return {'ok': False, 'error': str(e)}
    odds._state = None
    for p in odds.providers:
        p.remaining = None
    return {'ok': True, 'message': 'odds cache and provider state cleared'}


@app.get("/api/raw/{name}/{league}")
def raw_provider(name: str, league: str):
    """Inspect one provider's unparsed response for a league (for verifying
    adapters against live data). Returns odds data only — never the API key."""
    import json as _json
    for p in odds.providers:
        if p.name == name:
            if not p.configured:
                return {'provider': name, 'error': 'not configured'}
            try:
                data = p.raw_fetch(league)
                return {'provider': name, 'league': league,
                        'raw_truncated': _json.dumps(data)[:6000]}
            except Exception as e:
                return {'provider': name, 'league': league, 'error': str(e)}
    return {'error': f'unknown provider {name}'}


@app.get("/api/providers")
def providers():
    """Odds providers in fallback order, with remaining quota where known."""
    return {'providers': odds.status(), 'configured': odds.is_configured}


@app.get("/api/diagnostics")
def diagnostics():
    """Safe diagnostics endpoint — reveals state without leaking secrets."""
    return {
        'odds_providers': odds.status(),
        'odds_configured': odds.is_configured,
        'models_trained': len([p for p in MODELS_DIR.glob('*.pkl')]) if MODELS_DIR.exists() else 0,
        'models_cached': len(_model_cache),
    }

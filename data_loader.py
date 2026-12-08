"""Download & load historical match data from multiple sources.

Sources (merged and de-duplicated per league):
  1. football-data.co.uk main CSVs    — the freshest source for the main
     European leagues (updated within hours of each match). Primary.
  2. football-data.co.uk "new" extra  — one CSV per non-European league
     (MLS, Liga MX, Brazil, Argentina, J-League, Scandinavia...). Keeps those
     leagues fresh. Best-effort: skipped silently if unavailable.
  3. GitHub mirror (xgabora/Club-Football-Match-Data) — a single consolidated
     CSV (2000->present for Europe) used for extra history, redundancy and as
     a fallback when the above are unreachable. Source diversity.

Each loader normalises to columns: Date, HomeTeam, AwayTeam, FTHG, FTAG.
A league trains on whatever sources return data; missing sources are skipped.
"""
from __future__ import annotations

import io
from pathlib import Path
from typing import List, Optional

import pandas as pd
import requests

# ---------------------------------------------------------------- leagues
# Keys are our internal league codes. Fields:
#   name     : display name
#   odds_key : The Odds API sport key for live fixtures (None = train/custom only)
#   fd       : football-data.co.uk MAIN code (per-season mmz4281 CSVs)
#   fd_new   : football-data.co.uk "new" extra-league file code
#   ds       : Division code in the GitHub consolidated dataset
LEAGUES = {
    # --- Europe: football-data.co.uk main CSVs + GitHub dataset ---
    'E0':  {'name': 'Premier League',      'odds_key': 'soccer_epl',                        'fd': 'E0',  'ds': 'E0', 'group': 'England & Scotland',},
    'E1':  {'name': 'Championship',         'odds_key': 'soccer_efl_champ',                  'fd': 'E1',  'ds': 'E1', 'group': 'England & Scotland',},
    'E2':  {'name': 'League One (England)', 'odds_key': 'soccer_england_league1',            'fd': 'E2',  'ds': 'E2', 'group': 'England & Scotland',},
    'E3':  {'name': 'League Two (England)', 'odds_key': 'soccer_england_league2',            'fd': 'E3',  'ds': 'E3', 'group': 'England & Scotland',},
    'SC0': {'name': 'Scottish Premiership', 'odds_key': 'soccer_spl',                        'fd': 'SC0', 'ds': 'SC0', 'group': 'England & Scotland',},
    'SP1': {'name': 'La Liga',              'odds_key': 'soccer_spain_la_liga',              'fd': 'SP1', 'ds': 'SP1', 'group': 'Europe - Top',},
    'SP2': {'name': 'La Liga 2',            'odds_key': 'soccer_spain_segunda_division',     'fd': 'SP2', 'ds': 'SP2', 'group': 'Europe - Second tier',},
    'D1':  {'name': 'Bundesliga',           'odds_key': 'soccer_germany_bundesliga',         'fd': 'D1',  'ds': 'D1', 'group': 'Europe - Top',},
    'D2':  {'name': 'Bundesliga 2',         'odds_key': 'soccer_germany_bundesliga2',        'fd': 'D2',  'ds': 'D2', 'group': 'Europe - Second tier',},
    'I1':  {'name': 'Serie A',              'odds_key': 'soccer_italy_serie_a',              'fd': 'I1',  'ds': 'I1', 'group': 'Europe - Top',},
    'I2':  {'name': 'Serie B',              'odds_key': 'soccer_italy_serie_b',              'fd': 'I2',  'ds': 'I2', 'group': 'Europe - Second tier',},
    'F1':  {'name': 'Ligue 1',              'odds_key': 'soccer_france_ligue_one',           'fd': 'F1',  'ds': 'F1', 'group': 'Europe - Top',},
    'F2':  {'name': 'Ligue 2',              'odds_key': 'soccer_france_ligue_two',           'fd': 'F2',  'ds': 'F2', 'group': 'Europe - Second tier',},
    'N1':  {'name': 'Eredivisie',           'odds_key': 'soccer_netherlands_eredivisie',     'fd': 'N1',  'ds': 'N1', 'group': 'Europe - Top',},
    'B1':  {'name': 'Belgian Pro League',   'odds_key': 'soccer_belgium_first_div',          'fd': 'B1',  'ds': 'B1', 'group': 'Europe - Top',},
    'P1':  {'name': 'Primeira Liga',        'odds_key': 'soccer_portugal_primeira_liga',     'fd': 'P1',  'ds': 'P1', 'group': 'Europe - Top',},
    'T1':  {'name': 'Super Lig',            'odds_key': 'soccer_turkey_super_league',        'fd': 'T1',  'ds': 'T1', 'group': 'Europe - Top',},
    'G1':  {'name': 'Super League Greece',  'odds_key': 'soccer_greece_super_league',        'fd': 'G1',  'ds': 'G1', 'group': 'Europe - Top',},
    # --- Rest of the world: football-data.co.uk "new" files + GitHub dataset ---
    'USA': {'name': 'MLS',                  'odds_key': 'soccer_usa_mls',                    'fd_new': 'USA', 'ds': 'USA', 'group': 'Americas',},
    'BRA': {'name': 'Brazil Serie A',       'odds_key': 'soccer_brazil_campeonato',          'fd_new': 'BRA', 'ds': 'BRA', 'group': 'Americas',},
    'ARG': {'name': 'Argentina Primera',    'odds_key': 'soccer_argentina_primera_division', 'fd_new': 'ARG', 'ds': 'ARG', 'group': 'Americas',},
    'MEX': {'name': 'Liga MX',              'odds_key': 'soccer_mexico_ligamx',              'fd_new': 'MEX', 'ds': 'MEX', 'group': 'Americas',},
    'JPN': {'name': 'J1 League',            'odds_key': 'soccer_japan_j_league',             'fd_new': 'JPN', 'ds': 'JAP', 'group': 'Rest of the World',},
    'SWE': {'name': 'Allsvenskan',          'odds_key': 'soccer_sweden_allsvenskan',         'fd_new': 'SWE', 'ds': 'SWE', 'group': 'Rest of the World',},
    'NOR': {'name': 'Eliteserien',          'odds_key': 'soccer_norway_eliteserien',         'fd_new': 'NOR', 'ds': 'NOR', 'group': 'Rest of the World',},
    'DNK': {'name': 'Danish Superliga',     'odds_key': 'soccer_denmark_superliga',          'fd_new': 'DNK', 'ds': 'DEN', 'group': 'Rest of the World',},
    'AUT': {'name': 'Austrian Bundesliga',  'odds_key': 'soccer_austria_bundesliga',         'fd_new': 'AUT', 'ds': 'AUT', 'group': 'Rest of the World',},
    'SUI': {'name': 'Swiss Super League',   'odds_key': 'soccer_switzerland_superleague',    'fd_new': 'SWZ', 'ds': 'SUI', 'group': 'Rest of the World',},
    'POL': {'name': 'Ekstraklasa',          'odds_key': 'soccer_poland_ekstraklasa',         'fd_new': 'POL', 'ds': 'POL', 'group': 'Rest of the World',},
    'IRL': {'name': 'League of Ireland',    'odds_key': 'soccer_league_of_ireland',          'fd_new': 'IRL', 'ds': 'IRL', 'group': 'Rest of the World',},
}

BASE_URL = "https://www.football-data.co.uk/mmz4281"
NEW_URL = "https://www.football-data.co.uk/new"
GITHUB_MATCHES = ("https://raw.githubusercontent.com/xgabora/"
                  "Club-Football-Match-Data-2000-2025/main/data/Matches.csv")

REQUIRED = ['Date', 'HomeTeam', 'AwayTeam', 'FTHG', 'FTAG']


def season_codes(n_seasons: int = 3) -> List[str]:
    """Season codes like '2324' for 2023-24. Latest N seasons."""
    import datetime as dt
    now = dt.date.today()
    start_year = now.year if now.month >= 8 else now.year - 1
    return [f"{str(y)[2:]}{str(y+1)[2:]}"
            for y in range(start_year, start_year - n_seasons, -1)]


def _pick(df: pd.DataFrame, *names):
    for n in names:
        if n in df.columns:
            return df[n]
    return None


def _normalize(df: pd.DataFrame, dayfirst: bool) -> Optional[pd.DataFrame]:
    """Map a raw football CSV (any of the three source layouts) to the
    standard columns, or return None if the essentials are missing."""
    home = _pick(df, 'HomeTeam', 'Home')
    away = _pick(df, 'AwayTeam', 'Away')
    hg = _pick(df, 'FTHG', 'HG', 'FTHome')
    ag = _pick(df, 'FTAG', 'AG', 'FTAway')
    date = _pick(df, 'Date', 'MatchDate')
    if any(c is None for c in (home, away, hg, ag, date)):
        return None
    out = pd.DataFrame({
        'Date': pd.to_datetime(date, dayfirst=dayfirst, errors='coerce'),
        'HomeTeam': home.astype(str).str.strip(),
        'AwayTeam': away.astype(str).str.strip(),
        'FTHG': pd.to_numeric(hg, errors='coerce'),
        'FTAG': pd.to_numeric(ag, errors='coerce'),
    })
    return out.dropna(subset=REQUIRED)


def _get(url: str, timeout: int = 30) -> Optional[bytes]:
    try:
        r = requests.get(url, timeout=timeout)
        if r.status_code != 200:
            return None
        return r.content
    except Exception as e:
        print(f"  fetch failed {url}: {e}")
        return None


def _load_fd_main(code: str, n_seasons: int, cache_dir: Optional[Path]) -> Optional[pd.DataFrame]:
    frames = []
    for season in season_codes(n_seasons):
        cache = (cache_dir / f"fd_{code}_{season}.csv") if cache_dir else None
        content = cache.read_bytes() if (cache and cache.exists()) else None
        if content is None:
            content = _get(f"{BASE_URL}/{season}/{code}.csv")
            if content and cache:
                cache.write_bytes(content)
        if not content:
            continue
        try:
            raw = pd.read_csv(io.BytesIO(content), encoding='latin-1')
        except Exception:
            continue
        norm = _normalize(raw, dayfirst=True)
        if norm is not None and len(norm):
            frames.append(norm)
    return pd.concat(frames, ignore_index=True) if frames else None


def _load_fd_new(code: str, cache_dir: Optional[Path]) -> Optional[pd.DataFrame]:
    """football-data.co.uk 'new' extra-league file (one CSV, all seasons).
    Best-effort: any failure returns None and the other sources carry on."""
    cache = (cache_dir / f"fdnew_{code}.csv") if cache_dir else None
    content = _get(f"{NEW_URL}/{code}.csv")
    if content and cache:
        cache.write_bytes(content)
    elif content is None and cache and cache.exists():
        content = cache.read_bytes()
    if not content:
        return None
    try:
        raw = pd.read_csv(io.BytesIO(content), encoding='latin-1')
    except Exception:
        return None
    return _normalize(raw, dayfirst=True)


_GH_COLS = ['MatchDate', 'HomeTeam', 'AwayTeam', 'FTHome', 'FTAway']


def _ensure_github_split(cache_dir: Path) -> bool:
    """Split the big consolidated CSV into small per-division files once,
    streaming row-by-row so peak memory stays low. This matters on small
    hosts (e.g. Railway Free, 0.5 GB RAM): every league then reads only its
    own few-hundred-KB file instead of the full 45 MB CSV. Returns True when
    per-division files are available."""
    marker = cache_dir / "_gh_split.done"
    if marker.exists():
        return True
    big = cache_dir / "_github_matches.csv"
    if not big.exists():
        content = _get(GITHUB_MATCHES, timeout=90)
        if not content:
            return False
        big.write_bytes(content)
    import csv as _csv
    handles = {}
    writers = {}
    try:
        with open(big, newline='', encoding='utf-8', errors='replace') as f:
            reader = _csv.DictReader(f)
            for row in reader:
                d = row.get('Division')
                if not d:
                    continue
                w = writers.get(d)
                if w is None:
                    fh = open(cache_dir / f"gh_{d}.csv", 'w', newline='', encoding='utf-8')
                    w = _csv.DictWriter(fh, fieldnames=_GH_COLS)
                    w.writeheader()
                    handles[d] = fh
                    writers[d] = w
                w.writerow({c: row.get(c, '') for c in _GH_COLS})
    except Exception as e:
        print(f"  github split failed: {e}")
        for fh in handles.values():
            fh.close()
        return False
    for fh in handles.values():
        fh.close()
    marker.write_text("ok")
    try:
        big.unlink()  # per-division files are enough now; free the space
    except OSError:
        pass
    return True


def _load_github(ds_code: str, cache_dir: Optional[Path]) -> Optional[pd.DataFrame]:
    """One division from the GitHub dataset, read from its small pre-split
    per-division file to keep memory low. Without a cache dir, falls back to a
    direct filtered read of the full CSV."""
    if cache_dir is None:
        content = _get(GITHUB_MATCHES, timeout=90)
        if not content:
            return None
        try:
            raw = pd.read_csv(io.BytesIO(content), encoding='utf-8',
                              usecols=['Division'] + _GH_COLS)
        except Exception:
            return None
        raw = raw[raw['Division'] == ds_code]
        return _normalize(raw, dayfirst=False) if len(raw) else None

    if not _ensure_github_split(cache_dir):
        return None
    path = cache_dir / f"gh_{ds_code}.csv"
    if not path.exists():
        return None
    try:
        raw = pd.read_csv(path, encoding='utf-8')
    except Exception as e:
        print(f"  github split read failed {ds_code}: {e}")
        return None
    return _normalize(raw, dayfirst=False) if len(raw) else None


def download_league(code: str, n_seasons: int = 3,
                    cache_dir: Optional[Path] = None) -> pd.DataFrame:
    """Load one league from all configured sources, merged & de-duplicated,
    limited to roughly the last n_seasons years."""
    cache_dir = Path(cache_dir) if cache_dir else None
    if cache_dir:
        cache_dir.mkdir(parents=True, exist_ok=True)
    info = LEAGUES.get(code, {})

    frames = []
    if info.get('fd'):
        f = _load_fd_main(info['fd'], n_seasons, cache_dir)
        if f is not None: frames.append(f)
    if info.get('fd_new'):
        f = _load_fd_new(info['fd_new'], cache_dir)
        if f is not None: frames.append(f)
    if info.get('ds'):
        f = _load_github(info['ds'], cache_dir)
        if f is not None: frames.append(f)

    if not frames:
        return pd.DataFrame(columns=REQUIRED + ['League'])

    df = pd.concat(frames, ignore_index=True).dropna(subset=REQUIRED)
    df['FTHG'] = df['FTHG'].astype(int)
    df['FTAG'] = df['FTAG'].astype(int)
    df = (df.sort_values('Date')
            .drop_duplicates(subset=['Date', 'HomeTeam', 'AwayTeam'], keep='first'))
    # Keep roughly the last n_seasons years (by date) to bound size.
    if len(df):
        cutoff = df['Date'].max() - pd.DateOffset(years=n_seasons)
        df = df[df['Date'] >= cutoff]
    df['League'] = code
    return df.reset_index(drop=True)


def download_all(n_seasons: int = 3, cache_dir: Optional[Path] = None) -> pd.DataFrame:
    frames = []
    for code in LEAGUES:
        print(f"Fetching {LEAGUES[code]['name']} ({code})...")
        df = download_league(code, n_seasons, cache_dir)
        if len(df):
            frames.append(df)
            print(f"  {len(df)} matches")
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()

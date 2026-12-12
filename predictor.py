"""Poisson / Dixon-Coles football match predictor.

Model: Dixon-Coles (1997) extension of the bivariate Poisson goals model,
fitted by maximum likelihood on historical results with:

  * Exponential time-decay weighting — recent matches count for more than
    old ones (phi = exp(-xi * age_in_days)). This is the recency mechanism
    from the original Dixon-Coles paper; without it a game from three
    seasons ago would count the same as one played last week.
  * Dixon-Coles low-score correction for the correlated 0-0 / 1-0 / 0-1 / 1-1
    outcomes.
  * A conservative fallback profile for teams not seen in the training
    window (newly promoted sides, early season), so a fixture still gets a
    usable estimate instead of failing outright.
"""
from __future__ import annotations

import pickle
import re
import unicodedata
from pathlib import Path
from typing import Dict, List, Optional


def _canon(name: str) -> str:
    """Canonical form for fuzzy team-name matching: strip accents, lowercase,
    drop punctuation, collapse whitespace. "Málaga" -> "malaga",
    "Paris Saint-Germain" -> "paris saint germain"."""
    s = unicodedata.normalize('NFKD', name or '')
    s = ''.join(c for c in s if not unicodedata.combining(c))
    s = s.lower().replace('&', ' and ')
    s = re.sub(r"[^a-z0-9 ]", ' ', s)
    return re.sub(r'\s+', ' ', s).strip()


# Full / alternative feed names -> football-data.co.uk short forms, keyed by
# canonical form. Only applied when the target exists in the league's data,
# so a global table is safe across leagues.
_ALIASES = {
    # Premier League
    'manchester united': 'Man United', 'manchester city': 'Man City',
    'newcastle united': 'Newcastle', 'tottenham hotspur': 'Tottenham',
    'wolverhampton wanderers': 'Wolves', 'west ham united': 'West Ham',
    'nottingham forest': "Nott'm Forest", 'brighton and hove albion': 'Brighton',
    'afc bournemouth': 'Bournemouth', 'leicester city': 'Leicester',
    'leeds united': 'Leeds', 'ipswich town': 'Ipswich',
    # La Liga
    'atletico madrid': 'Ath Madrid', 'atletico de madrid': 'Ath Madrid',
    'athletic club': 'Ath Bilbao', 'athletic bilbao': 'Ath Bilbao',
    'real betis': 'Betis', 'real sociedad': 'Sociedad', 'rayo vallecano': 'Vallecano',
    'celta vigo': 'Celta', 'rc celta': 'Celta', 'rc celta de vigo': 'Celta',
    'espanyol': 'Espanol', 'rcd espanyol': 'Espanol', 'deportivo alaves': 'Alaves',
    'deportivo la coruna': 'La Coruna', 'real oviedo': 'Oviedo',
    'racing santander': 'Santander', 'real valladolid': 'Valladolid',
    'ud las palmas': 'Las Palmas', 'ud almeria': 'Almeria', 'cd leganes': 'Leganes',
    'rcd mallorca': 'Mallorca',
    # Ligue 1
    'paris saint germain': 'Paris SG', 'psg': 'Paris SG', 'as monaco': 'Monaco',
    'as saint etienne': 'St Etienne', 'saint etienne': 'St Etienne',
    'stade rennais': 'Rennes', 'stade brestois': 'Brest', 'stade de reims': 'Reims',
    'rc lens': 'Lens', 'losc lille': 'Lille', 'losc': 'Lille', 'ogc nice': 'Nice',
    'fc nantes': 'Nantes', 'fc metz': 'Metz', 'fc lorient': 'Lorient',
    'olympique lyonnais': 'Lyon', 'olympique de marseille': 'Marseille',
    'olympique marseille': 'Marseille', 'montpellier hsc': 'Montpellier',
    'toulouse fc': 'Toulouse', 'rc strasbourg': 'Strasbourg', 'rc strasbourg alsace': 'Strasbourg',
    # Serie A
    'inter milan': 'Inter', 'internazionale': 'Inter', 'fc internazionale': 'Inter',
    'ac milan': 'Milan', 'as roma': 'Roma', 'ssc napoli': 'Napoli',
    'hellas verona': 'Verona', 'ac monza': 'Monza', 'us lecce': 'Lecce',
    'us sassuolo': 'Sassuolo', 'acf fiorentina': 'Fiorentina',
    # Bundesliga
    'bayern munich': 'Bayern Munich', 'fc bayern munich': 'Bayern Munich',
    'bayern munchen': 'Bayern Munich', 'fc bayern munchen': 'Bayern Munich',
    'borussia dortmund': 'Dortmund', 'bayer leverkusen': 'Leverkusen',
    'bayer 04 leverkusen': 'Leverkusen', 'eintracht frankfurt': 'Ein Frankfurt',
    'borussia monchengladbach': "M'gladbach", 'vfb stuttgart': 'Stuttgart',
    'vfl wolfsburg': 'Wolfsburg', 'fc koln': 'FC Koln', '1 fc koln': 'FC Koln',
    'union berlin': 'Union Berlin', '1 fc union berlin': 'Union Berlin',
    'werder bremen': 'Werder Bremen', 'sv werder bremen': 'Werder Bremen',
    'tsg hoffenheim': 'Hoffenheim', 'tsg 1899 hoffenheim': 'Hoffenheim',
    'fc st pauli': 'St Pauli', 'st pauli': 'St Pauli', '1 fc heidenheim': 'Heidenheim',
    'sc freiburg': 'Freiburg', 'fc augsburg': 'Augsburg', 'mainz 05': 'Mainz',
    '1 fsv mainz 05': 'Mainz', 'fc schalke 04': 'Schalke 04', 'hamburger sv': 'Hamburg',
    # England lower divisions
    'bristol rovers': 'Bristol Rvs', 'mk dons': 'Milton Keynes Dons',
}

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import poisson


class PoissonPredictor:
    """Dixon-Coles (1997) extension of the basic Poisson goals model."""

    def __init__(self, use_dixon_coles: bool = True, half_life_days: Optional[float] = 365.0):
        self.use_dixon_coles = use_dixon_coles
        # Half-life of a result's influence, in days. A match this old counts
        # half as much as a match played today. 365 days was chosen by a
        # walk-forward backtest (RPS) over 5k+ matches in the top 5 European
        # leagues: it beat equal-weight and shorter half-lives (120d/75d
        # actively hurt, because top-flight team strength is fairly
        # persistent). Set to None to disable time weighting.
        self.half_life_days = half_life_days
        self.team_params: Dict[str, Dict[str, float]] = {}
        self.home_advantage = 0.3
        self.rho = -0.1
        self.league: Optional[str] = None
        # Fallback profile for unknown/promoted teams (set during fit).
        self.baseline_attack = 0.0
        self.baseline_defense = 0.0
        # Diagnostics
        self.n_matches = 0
        self.effective_n = 0.0
        self.trained_through: Optional[str] = None
        self.matches = pd.DataFrame(columns=['Date', 'HomeTeam', 'AwayTeam', 'FTHG', 'FTAG'])

    # ------------------------------------------------------------------ fit

    def _time_weights(self, df: pd.DataFrame, ref_date=None) -> np.ndarray:
        """Exponential decay weight per match based on its age in days."""
        if not self.half_life_days or 'Date' not in df.columns:
            return np.ones(len(df))
        dates = pd.to_datetime(df['Date'], dayfirst=True, errors='coerce')
        ref = pd.to_datetime(ref_date) if ref_date is not None else dates.max()
        if pd.isna(ref):
            return np.ones(len(df))
        age = (ref - dates).dt.days.astype('float64')
        med = age.median()
        age = age.fillna(med if np.isfinite(med) else 0.0)
        age = np.clip(age.values, 0.0, None)
        xi = np.log(2.0) / float(self.half_life_days)
        self.trained_through = str(pd.Timestamp(ref).date())
        return np.exp(-xi * age)

    def fit(self, df: pd.DataFrame, league: Optional[str] = None,
            max_iter: int = 200, ref_date=None):
        """Fit via weighted MLE. df needs: HomeTeam, AwayTeam, FTHG, FTAG
        and, for time weighting, Date."""
        self.league = league
        teams = sorted(set(df['HomeTeam']).union(df['AwayTeam']))
        n = len(teams)
        idx = {t: i for i, t in enumerate(teams)}

        home_ids = df['HomeTeam'].map(idx).values
        away_ids = df['AwayTeam'].map(idx).values
        hg = df['FTHG'].values.astype(int)
        ag = df['FTAG'].values.astype(int)

        weights = self._time_weights(df, ref_date)

        x0 = np.concatenate([np.zeros(n), np.zeros(n), [0.3], [-0.1]])

        def neg_log_lik(params):
            atk = params[:n]; dfn = params[n:2*n]
            ha = params[2*n]; rho = params[2*n + 1]
            lam_h = np.clip(np.exp(atk[home_ids] + dfn[away_ids] + ha), 0.01, 10)
            lam_a = np.clip(np.exp(atk[away_ids] + dfn[home_ids]), 0.01, 10)
            log_p = poisson.logpmf(hg, lam_h) + poisson.logpmf(ag, lam_a)
            if self.use_dixon_coles:
                adj = self._dc_adj_vec(hg, ag, lam_h, lam_a, rho)
                log_p = log_p + np.log(np.clip(adj, 1e-10, None))
            return -np.sum(weights * log_p)

        constraints = [{'type': 'eq', 'fun': lambda x: np.sum(x[:n])}]
        result = minimize(neg_log_lik, x0, constraints=constraints,
                          method='SLSQP', options={'maxiter': max_iter})
        p = result.x
        self.team_params = {t: {'attack': p[idx[t]], 'defense': p[n + idx[t]]}
                            for t in teams}
        self.home_advantage = p[2*n]
        self.rho = p[2*n + 1]

        # Conservative fallback for unseen teams. Promoted / newly-added sides
        # are, on average, below the league mean: give them a weak attack
        # (25th percentile) and a leaky defence (75th percentile of the
        # defence parameter, where higher = concedes more).
        atks = np.array([v['attack'] for v in self.team_params.values()])
        dfns = np.array([v['defense'] for v in self.team_params.values()])
        self.baseline_attack = float(np.percentile(atks, 25)) if len(atks) else 0.0
        self.baseline_defense = float(np.percentile(dfns, 75)) if len(dfns) else 0.0

        self.n_matches = int(len(df))
        self.effective_n = float(np.sum(weights))
        # Keep the cleaned match list for stats views (standings, form, H2H).
        try:
            mt = df[['Date', 'HomeTeam', 'AwayTeam', 'FTHG', 'FTAG']].copy()
            mt['Date'] = pd.to_datetime(mt['Date'], errors='coerce')
            self.matches = mt
        except Exception:
            self.matches = pd.DataFrame(columns=['Date', 'HomeTeam', 'AwayTeam', 'FTHG', 'FTAG'])
        return self

    @staticmethod
    def _dc_adj_vec(hg, ag, lam_h, lam_a, rho):
        adj = np.ones_like(lam_h)
        m00 = (hg == 0) & (ag == 0); m01 = (hg == 0) & (ag == 1)
        m10 = (hg == 1) & (ag == 0); m11 = (hg == 1) & (ag == 1)
        adj[m00] = 1 - lam_h[m00] * lam_a[m00] * rho
        adj[m01] = 1 + lam_h[m01] * rho
        adj[m10] = 1 + lam_a[m10] * rho
        adj[m11] = 1 - rho
        return adj

    # -------------------------------------------------------------- predict

    def known_teams(self) -> List[str]:
        return sorted(self.team_params.keys())

    def _resolve(self, team: str):
        """Map a provider's team name to one this model knows, tolerating accents
        and feed wording differences ("Málaga" -> "Malaga",
        "Paris Saint-Germain" -> "Paris SG", "Atlético Madrid" -> "Ath Madrid",
        "Brentford FC" -> "Brentford"). Returns the known name, or None."""
        if not team:
            return None
        if team in self.team_params:
            return team
        t = team.strip()
        if t in self.team_params:
            return t
        # canonical index of known teams (accent/punctuation-insensitive)
        if not hasattr(self, '_canon_index'):
            self._canon_index = {_canon(k): k for k in self.team_params}
        c = _canon(t)
        # explicit alias -> known short form (only if that team exists here)
        tgt = _ALIASES.get(c)
        if tgt and tgt in self.team_params:
            return tgt
        # accent/punctuation-insensitive exact match
        if c in self._canon_index:
            return self._canon_index[c]
        # drop a trailing club suffix, then retry exact + canonical
        for suf in (' FC', ' AFC', ' CF', ' SC', ' SV', ' CD'):
            if t.endswith(suf):
                s = t[:-len(suf)].strip()
                if s in self.team_params:
                    return s
                if _canon(s) in self._canon_index:
                    return self._canon_index[_canon(s)]
        # known team is the leading word(s) of the provider name (longest wins)
        best = None
        for ck, k in self._canon_index.items():
            if c == ck or c.startswith(ck + ' '):
                if best is None or len(ck) > len(best[0]):
                    best = (ck, k)
        if best:
            return best[1]
        # or the provider name is the leading word(s) of a known team
        for ck, k in self._canon_index.items():
            if ck.startswith(c + ' '):
                return k
        return None

    def _params_for(self, team: str):
        """Return (params, is_known). Unknown teams get the fallback profile."""
        p = self.team_params.get(team)
        if p is not None:
            return p, True
        r = self._resolve(team)
        if r is not None:
            return self.team_params[r], True
        return {'attack': self.baseline_attack, 'defense': self.baseline_defense}, False

    def predict_match(self, home: str, away: str, max_goals: int = 6,
                      allow_unknown: bool = False) -> Dict:
        h, h_known = self._params_for(home)
        a, a_known = self._params_for(away)
        unknown = [t for t, k in ((home, h_known), (away, a_known)) if not k]
        if unknown and not allow_unknown:
            raise ValueError(f"Unknown team(s): {unknown}")

        lam_h = float(np.exp(h['attack'] + a['defense'] + self.home_advantage))
        lam_a = float(np.exp(a['attack'] + h['defense']))

        i = np.arange(max_goals + 1)
        p_h = poisson.pmf(i, lam_h); p_a = poisson.pmf(i, lam_a)
        m = np.outer(p_h, p_a)
        if self.use_dixon_coles:
            # Clamp rho to the range that keeps all four adjusted cells
            # non-negative for these particular lambdas.
            lo = max(-1.0 / lam_h, -1.0 / lam_a)
            hi = min(1.0 / (lam_h * lam_a), 1.0)
            rho = min(max(self.rho, lo + 1e-6), hi - 1e-6)
            m[0, 0] *= 1 - lam_h * lam_a * rho
            m[0, 1] *= 1 + lam_h * rho
            m[1, 0] *= 1 + lam_a * rho
            m[1, 1] *= 1 - rho
        m = np.clip(m, 0, None)
        m /= m.sum()

        home_win = float(np.tril(m, -1).sum())
        draw = float(np.diag(m).sum())
        away_win = float(np.triu(m, 1).sum())
        goals_grid = np.add.outer(np.arange(max_goals+1), np.arange(max_goals+1))
        over_2_5 = float(m[goals_grid > 2].sum())
        under_2_5 = float(m[goals_grid <= 2].sum())
        over_1_5 = float(m[goals_grid > 1].sum())
        over_3_5 = float(m[goals_grid > 3].sum())
        btts_yes = float(m[1:, 1:].sum())
        cs_home = float(m[:, 0].sum())   # away team fails to score
        cs_away = float(m[0, :].sum())   # home team fails to score

        flat = sorted(
            [(float(m[i, j]), f"{i}-{j}") for i in range(max_goals + 1)
             for j in range(max_goals + 1)],
            reverse=True
        )
        top = [{'score': s, 'pct': round(p * 100, 1)} for p, s in flat[:5]]

        result = {
            'home': home, 'away': away,
            'expected_goals': {'home': round(lam_h, 2), 'away': round(lam_a, 2)},
            'win_probs': {
                'home': round(home_win * 100, 1),
                'draw': round(draw * 100, 1),
                'away': round(away_win * 100, 1),
            },
            'goals': {
                'over_1_5': round(over_1_5 * 100, 1),
                'under_1_5': round((1 - over_1_5) * 100, 1),
                'over_2_5': round(over_2_5 * 100, 1),
                'under_2_5': round(under_2_5 * 100, 1),
                'over_3_5': round(over_3_5 * 100, 1),
                'under_3_5': round((1 - over_3_5) * 100, 1),
            },
            'btts': {
                'yes': round(btts_yes * 100, 1),
                'no': round((1 - btts_yes) * 100, 1),
            },
            'double_chance': {
                'home_or_draw': round((home_win + draw) * 100, 1),
                'home_or_away': round((home_win + away_win) * 100, 1),
                'draw_or_away': round((draw + away_win) * 100, 1),
            },
            'clean_sheet': {
                'home': round(cs_home * 100, 1),
                'away': round(cs_away * 100, 1),
            },
            'top_scorelines': top,
        }
        if unknown:
            # Estimate based on the fallback profile — flag it clearly.
            result['estimated'] = True
            result['unknown_teams'] = unknown
        return result

    def value_bets(self, home: str, away: str, odds: Dict[str, float],
                   min_edge: float = 3.0, allow_unknown: bool = False) -> Dict:
        """Compare model to decimal odds. odds keys: home, draw, away.

        A pick is flagged as value only when it has a positive expected-value
        edge at the best available price AND the model rates it more likely
        than the de-vigged market consensus. The second test removes false
        positives created by a single generous bookmaker quote. Picks on an
        estimated (unknown-team) fixture are never flagged as value.
        """
        pred = self.predict_match(home, away, allow_unknown=allow_unknown)
        estimated = bool(pred.get('estimated'))
        wp = pred['win_probs']
        model_p = {'home': wp['home']/100, 'draw': wp['draw']/100, 'away': wp['away']/100}

        # De-vig: normalise implied probabilities so they sum to 1, stripping
        # the bookmaker overround to get a fair market consensus probability.
        inv = {k: 1.0 / odds[k] for k in ('home', 'draw', 'away')
               if odds.get(k)}
        overround = sum(inv.values())
        market_p = {k: v / overround for k, v in inv.items()} if overround > 0 else {}

        out = {}
        for k in ('home', 'draw', 'away'):
            if not odds.get(k):
                continue
            edge = (model_p[k] * odds[k] - 1) * 100
            mkt = market_p.get(k)
            beats_market = (mkt is None) or (model_p[k] > mkt)
            out[k] = {
                'odds': odds[k],
                'model_prob': round(model_p[k] * 100, 1),
                'implied_prob': round(100 / odds[k], 1),
                'market_prob': round(mkt * 100, 1) if mkt is not None else None,
                'edge_pct': round(edge, 1),
                'is_value': bool(edge >= min_edge and beats_market and not estimated),
            }
        return out

    # --------------------------------------------------------------- stats

    def team_form(self, team: str, n: int = 5) -> List[Dict]:
        """Most-recent-first list of a team's last n results (W/D/L + goals)."""
        df = getattr(self, 'matches', None)
        if df is None or not len(df):
            return []
        rows = df[(df['HomeTeam'] == team) | (df['AwayTeam'] == team)].sort_values('Date').tail(n)
        out = []
        for _, r in rows.iterrows():
            home = r['HomeTeam'] == team
            gf = int(r['FTHG'] if home else r['FTAG'])
            ga = int(r['FTAG'] if home else r['FTHG'])
            res = 'W' if gf > ga else ('L' if gf < ga else 'D')
            out.append({
                'opp': r['AwayTeam'] if home else r['HomeTeam'],
                'ha': 'H' if home else 'A',
                'gf': gf, 'ga': ga, 'res': res,
            })
        return out[::-1]

    def head_to_head(self, home: str, away: str, n: int = 6) -> List[Dict]:
        """Most-recent-first list of recent meetings between two teams."""
        df = getattr(self, 'matches', None)
        if df is None or not len(df):
            return []
        mask = (((df['HomeTeam'] == home) & (df['AwayTeam'] == away)) |
                ((df['HomeTeam'] == away) & (df['AwayTeam'] == home)))
        rows = df[mask].sort_values('Date').tail(n)
        out = []
        for _, r in rows.iterrows():
            d = pd.Timestamp(r['Date'])
            out.append({
                'date': str(d.date()) if pd.notna(d) else None,
                'home': r['HomeTeam'], 'away': r['AwayTeam'],
                'fthg': int(r['FTHG']), 'ftag': int(r['FTAG']),
            })
        return out[::-1]

    def standings(self) -> Dict:
        """Current-season league table. The season boundary is detected as the
        start of the latest block of fixtures after the biggest date gap
        (>30 days), so it works for any league calendar."""
        df = getattr(self, 'matches', None)
        if df is None or not len(df):
            return {'season_from': None, 'table': []}
        df = df.dropna(subset=['Date']).sort_values('Date')
        if not len(df):
            return {'season_from': None, 'table': []}
        dates = list(df['Date'])
        season_start = dates[0]
        for i in range(len(dates) - 1, 0, -1):
            if (dates[i] - dates[i - 1]).days > 30:
                season_start = dates[i]
                break
        cur = df[df['Date'] >= season_start]
        tbl: Dict[str, Dict] = {}
        for _, r in cur.iterrows():
            h, a = r['HomeTeam'], r['AwayTeam']
            hg, ag = int(r['FTHG']), int(r['FTAG'])
            for t in (h, a):
                tbl.setdefault(t, {'team': t, 'P': 0, 'W': 0, 'D': 0, 'L': 0,
                                   'GF': 0, 'GA': 0, 'GD': 0, 'Pts': 0})
            for t, gf, ga in ((h, hg, ag), (a, ag, hg)):
                e = tbl[t]
                e['P'] += 1; e['GF'] += gf; e['GA'] += ga; e['GD'] = e['GF'] - e['GA']
                if gf > ga:
                    e['W'] += 1; e['Pts'] += 3
                elif gf < ga:
                    e['L'] += 1
                else:
                    e['D'] += 1; e['Pts'] += 1
        table = sorted(tbl.values(), key=lambda x: (-x['Pts'], -x['GD'], -x['GF']))
        for i, row in enumerate(table):
            row['pos'] = i + 1
        return {'season_from': str(pd.Timestamp(season_start).date()), 'table': table}

    def rankings(self) -> List[Dict]:
        """Model-based power ranking: each team's expected goals for / against a
        league-average opponent on neutral ground, and the resulting rating
        (expected goal difference)."""
        if not self.team_params:
            return []
        atks = np.array([v['attack'] for v in self.team_params.values()])
        dfns = np.array([v['defense'] for v in self.team_params.values()])
        abar = float(atks.mean()); dbar = float(dfns.mean())
        out = []
        for t, p in self.team_params.items():
            gf = float(np.exp(p['attack'] + dbar))
            ga = float(np.exp(abar + p['defense']))
            out.append({'team': t, 'exp_gf': round(gf, 2), 'exp_ga': round(ga, 2),
                        'rating': round(gf - ga, 2)})
        out.sort(key=lambda x: -x['rating'])
        for i, o in enumerate(out):
            o['rank'] = i + 1
        return out

    # ------------------------------------------------------------- persist

    def save(self, path: str):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, 'wb') as f:
            pickle.dump(self, f)

    @classmethod
    def load(cls, path: str) -> 'PoissonPredictor':
        with open(path, 'rb') as f:
            obj = pickle.load(f)
        # Back-compat: models pickled before these attributes existed.
        for attr, default in (('baseline_attack', 0.0), ('baseline_defense', 0.0),
                              ('half_life_days', 365.0), ('n_matches', 0),
                              ('effective_n', 0.0), ('trained_through', None)):
            if not hasattr(obj, attr):
                setattr(obj, attr, default)
        if not hasattr(obj, 'matches') or obj.matches is None:
            obj.matches = pd.DataFrame(columns=['Date', 'HomeTeam', 'AwayTeam', 'FTHG', 'FTAG'])
        return obj

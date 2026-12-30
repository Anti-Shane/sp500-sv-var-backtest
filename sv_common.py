"""Pieces shared by run_nuts.py and run_daily_nuts.py: data checks, chain starts, sampler diagnostics,
the failure-policy test, and SV prediction.

run_daily_nuts.py fingerprints this file, so a resumed daily run stops if anything here changes.
"""
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data/sp500_daily_returns.csv'
STAN = ROOT / 'sv_model.stan'
PARAMS = ['mu', 'phi', 'sigma']
# Dispersed (mu, phi, sigma) chain starts so R-hat can detect disagreement between chains.
# ponytail: copied from ../sv_forecast.py CHAIN_STARTS so this folder stays standalone.
CHAIN_STARTS = ((-1.5, 0.50, 0.50), (-0.3, 0.80, 0.30), (0.8, 0.95, 0.15), (2.0, 0.985, 0.08))
THRESHOLDS = {'rhat_max': 1.01, 'ess_bulk_min': 400.0, 'ess_tail_min': 400.0, 'ebfmi_min': 0.3}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def validate_data(df):
    df = df.copy()
    df['date'] = pd.to_datetime(df['date'], errors='raise')
    df['log_return_pct'] = pd.to_numeric(df['log_return_pct'], errors='raise')
    if not df['date'].is_monotonic_increasing or df['date'].duplicated().any():
        raise ValueError('Dates must be ordered and unique.')
    if not np.isfinite(df['log_return_pct'].to_numpy()).all():
        raise ValueError('Nonfinite return found.')
    if not set(df['split']).issubset({'train', 'test'}):
        raise ValueError('Unexpected split label.')
    train, test = df[df.split == 'train'], df[df.split == 'test']
    if len(train) < 2 or len(test) < 1 or train.date.max() >= test.date.min():
        raise ValueError('Invalid temporal train/test split.')
    return train, test


def chain_inits(chains, n_obs, rng):
    """One init per chain, cycling through CHAIN_STARTS; latent innovations z start near zero."""
    return [{'mu': mu, 'phi': phi, 'sigma': sigma, 'z': rng.normal(0, .05, n_obs).tolist()}
            for mu, phi, sigma in (CHAIN_STARTS[i % len(CHAIN_STARTS)] for i in range(chains))]


def ebfmi(energy):
    """E-BFMI per chain; CmdStanPy's method_variables()['energy__'] is draws x chains."""
    e = np.asarray(energy, dtype=float)
    return (np.mean(np.diff(e, axis=0) ** 2, axis=0) / np.var(e, axis=0, ddof=1)).tolist()


def sampler_diagnostics(summary, method, max_treedepth):
    """Compact diagnostics for (mu, phi, sigma) from fit.summary() and fit.method_variables().

    numpy max/min (not pandas) so a NaN propagates and then fails classify().
    """
    stats = summary.loc[PARAMS]
    return {'rhat_max': float(np.max(stats.R_hat.to_numpy())),
            'ess_bulk_min': float(np.min(stats.ESS_bulk.to_numpy())),
            'ess_tail_min': float(np.min(stats.ESS_tail.to_numpy())),
            'divergences': int(np.sum(method['divergent__'])),
            'max_treedepth_hits': int(np.sum(method['treedepth__'] >= max_treedepth)),
            'ebfmi_min': float(np.min(ebfmi(method['energy__'])))}


def classify(d):
    """Failure-policy test: ('ok' | 'warn' | 'fail', reasons).

    Each check is written as 'passes', so a NaN diagnostic fails rather than slipping through.
    """
    t = THRESHOLDS
    passes = {'rhat': d['rhat_max'] <= t['rhat_max'],
              'ess_bulk': d['ess_bulk_min'] >= t['ess_bulk_min'],
              'ess_tail': d['ess_tail_min'] >= t['ess_tail_min'],
              'divergences': d['divergences'] == 0,
              'ebfmi': d['ebfmi_min'] >= t['ebfmi_min']}
    reasons = [name for name, ok in passes.items() if not ok]
    if reasons:
        return 'fail', reasons
    if d['max_treedepth_hits'] > 0:
        return 'warn', ['max_treedepth']
    return 'ok', []


def predict(mu, phi, sigma, last_h, steps, seed):
    """Simulate `steps` days ahead from each joint posterior draw. Returns (volatility, centred return),
    each draws x steps; add the training mean to the returns yourself."""
    rng = np.random.default_rng(seed)
    h = last_h.copy()
    v = np.empty((len(h), steps), dtype=np.float64)
    y = np.empty_like(v)
    for t in range(steps):
        h = mu + phi * (h - mu) + sigma * rng.standard_normal(len(h))
        v[:, t] = np.exp(h / 2)
        y[:, t] = v[:, t] * rng.standard_normal(len(h))
    return v, y

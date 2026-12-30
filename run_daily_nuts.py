#!/usr/bin/env python3
"""Expanding-window, one-step SV forecasts for exploratory daily risk analysis.

Rerunning the same command resumes: finished dates are skipped. Any change in settings, profile,
data, Stan model, CmdStan version or the code a daily fit runs (this file and sv_common.py) stops the
run instead of mixing fits in one folder. The failure policy is FAILURE_POLICY below; it is also
written into run_metadata.json.
"""
import argparse
import json
import math
import os
import platform
import re
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from cmdstanpy import CmdStanModel, cmdstan_version

from sv_common import (CHAIN_STARTS, DATA, ROOT, STAN, THRESHOLDS, chain_inits, classify, predict,
                       sampler_diagnostics, sha256, validate_data)

RESULTS = ROOT / 'results'
PRODUCTION_MIN = {'chains': 4, 'warmup': 1000, 'draws': 1000}
SEED_BASE, RETRY_SEED_OFFSET, RETRY_ADAPT_DELTA = 270000, 100000, 0.99
SEED_RULE = (f'fit seed = {SEED_BASE} + calendar days from the first 2024 date '
             f'(+{RETRY_SEED_OFFSET} on the retry); prediction seed = fit seed actually used + 1')
FAILURE_POLICY = (
    f"fail if R-hat > {THRESHOLDS['rhat_max']}, bulk ESS < {THRESHOLDS['ess_bulk_min']:g}, "
    f"tail ESS < {THRESHOLDS['ess_tail_min']:g}, any post-warmup divergence, or E-BFMI < "
    f"{THRESHOLDS['ebfmi_min']} (a non-finite value also fails); warn on any maximum-treedepth hit. "
    f'A failed fit is retried once with adapt_delta={RETRY_ADAPT_DELTA} and seed+{RETRY_SEED_OFFSET}. '
    'If it still fails, status=fail and its draws are kept but flagged for Role 5. A sampler exception '
    'gives status=error with no draws; that date is retried on the next resume. The run exits with '
    'code 1 if any date ends in fail or error.')
_ERFC = np.vectorize(math.erfc, otypes=[float])


# ---------------------------------------------------------------------------- risk from one-day draws
def normal_cdf(z):
    return 0.5 * _ERFC(-np.asarray(z) / math.sqrt(2))


def normal_pdf(z):
    return np.exp(-0.5 * z * z) / math.sqrt(2 * math.pi)


def mixture_quantile(mean, vol, alpha):
    """alpha-quantile (alpha < 0.5) of the equal-weight mixture of N(mean, vol_i^2), by bisection."""
    lo, hi = mean - 40 * float(vol.max()), mean
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if normal_cdf((mid - mean) / vol).mean() < alpha:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def one_day_risk(mean, vol, draws):
    """Positive-loss VaR/ES of a long unit position.

    Main columns are exact for the predictive distribution (given each posterior draw the return is
    N(mean, vol_i^2), so the predictive is their mixture). The _mc columns are the plain draw-based
    estimates, kept as a check; they carry roughly 3% Monte Carlo noise at the 1% level.
    """
    q01, q025, q05 = (mixture_quantile(mean, vol, a) for a in (.01, .025, .05))
    z = (q025 - mean) / vol
    es = -float(np.mean(mean * normal_cdf(z) - vol * normal_pdf(z))) / .025
    m01, m025, m05 = np.quantile(draws, [.01, .025, .05])
    return {'var_99_pct': float(-q01), 'var_95_pct': float(-q05), 'es_975_pct': es,
            'var_99_pct_mc': float(-m01), 'var_95_pct_mc': float(-m05),
            'es_975_pct_mc': float(-np.mean(draws[draws <= m025]))}


# ---------------------------------------------------------------------------- one origin
def fit_origin(model, y, args, seed, adapt_delta):
    """One NUTS fit: joint draws of (mu, phi, sigma, h_T) with chain/draw labels, plus diagnostics."""
    inits = chain_inits(args.chains, len(y), np.random.default_rng(seed))
    # Raw chain CSVs are discarded. A Windows file lock on cleanup must not turn a good fit into an error.
    with tempfile.TemporaryDirectory(prefix='sv_daily_', ignore_cleanup_errors=True) as temporary:
        start = time.perf_counter()
        fit = model.sample(data={'T': len(y), 'y': y}, chains=args.chains,
                           parallel_chains=args.parallel_chains, iter_warmup=args.warmup,
                           iter_sampling=args.draws, seed=seed, inits=inits, adapt_delta=adapt_delta,
                           max_treedepth=args.max_treedepth, output_dir=temporary,
                           show_progress=False, refresh=100)
        seconds = time.perf_counter() - start
        draws_array = fit.draws(concat_chains=False)          # iterations x chains x columns
        names = list(fit.column_names)
        columns = {'mu': 'mu', 'phi': 'phi', 'sigma': 'sigma', 'h_T': f'h[{len(y)}]'}
        posterior = pd.DataFrame({key: draws_array[:, :, names.index(col)].ravel()
                                  for key, col in columns.items()})
        posterior['chain'] = np.tile(np.arange(1, args.chains + 1), draws_array.shape[0])
        posterior['draw'] = np.repeat(np.arange(1, draws_array.shape[0] + 1), args.chains)
        diagnostics = sampler_diagnostics(fit.summary(), fit.method_variables(), args.max_treedepth)
    return posterior, {**diagnostics, 'sample_wall_seconds': seconds}


def fit_with_retry(model, y, args, seed):
    """Apply the failure policy: if the first fit fails, retry once with adapt_delta=0.99 and a new seed."""
    result = None
    attempts = [(1, seed, args.adapt_delta), (2, seed + RETRY_SEED_OFFSET, RETRY_ADAPT_DELTA)]
    for attempt, fit_seed, adapt_delta in attempts:
        try:
            posterior, diagnostics = fit_origin(model, y, args, fit_seed, adapt_delta)
        except Exception:
            if result is None:
                raise              # first attempt crashed: recorded upstream as status=error
            return result          # retry crashed: keep the first attempt, already flagged fail
        status, reasons = classify(diagnostics)
        result = posterior, {**diagnostics, 'status': status, 'fail_reasons': ';'.join(reasons),
                             'attempt': attempt, 'seed': fit_seed, 'adapt_delta_used': adapt_delta}
        if status != 'fail':
            break
    return result


def write_atomic(path, text):
    """Write to a temporary name, then rename, so a crash never leaves a half-written file."""
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(text, newline='')   # no newline translation: pandas already chose the line ends
    for wait in (0.5, 2, 5, None):           # Windows: a reader (Excel, OneDrive, antivirus) may hold the file
        try:
            os.replace(temporary, path)
            return
        except PermissionError:
            if wait is None:
                raise
            time.sleep(wait)


def forecast_target(model, all_data, row, first_day, args, output):
    """Fit on data before the target date, save its draws, and return its summary row."""
    target = row.date
    historical = all_data[all_data.date < target]
    origin, day = historical.date.max().strftime('%Y-%m-%d'), target.strftime('%Y-%m-%d')
    mean = float(historical.log_return_pct.mean())
    y = (historical.log_return_pct - mean).to_numpy()
    recent = historical.log_return_pct.tail(20).to_numpy() - mean
    base = {'origin_date': origin, 'target_date': day, 'profile': args.profile,
            'actual_return_pct': float(row.log_return_pct), 'training_observations': len(y),
            'training_mean_pct': mean, 'benchmark_20d_rms_pct': float(np.sqrt(np.mean(recent ** 2)))}
    seed = SEED_BASE + int((target - first_day).days)
    try:
        posterior, diagnostics = fit_with_retry(model, y, args, seed)
    except Exception as error:     # record and keep going; this date is retried on the next resume
        message = ' '.join(f'{type(error).__name__}: {error}'.split())[:300]
        return {**base, 'status': 'error', 'fail_reasons': message, 'seed': seed}
    p = {k: posterior[k].to_numpy() for k in ('mu', 'phi', 'sigma', 'h_T')}
    vol, centred = predict(p['mu'], p['phi'], p['sigma'], p['h_T'], 1, diagnostics['seed'] + 1)
    vol, returns = vol[:, 0], mean + centred[:, 0]
    draws = pd.DataFrame({'origin_date': origin, 'target_date': day, 'horizon': 1, 'method': 'NUTS',
                          'chain': posterior.chain.to_numpy(), 'draw': posterior.draw.to_numpy(),
                          'return_pct': returns, 'volatility_pct': vol})
    write_atomic(output / 'draws' / f'{day}.csv', draws.to_csv(index=False, float_format='%.8g'))
    return {**base, **one_day_risk(mean, vol, returns), **diagnostics}


# ---------------------------------------------------------------------------- run folder and manifest
def run_config(args):
    """Everything that changes results. A resumed run must match this exactly."""
    version = cmdstan_version()
    config = {'profile': args.profile, 'chains': args.chains, 'warmup_per_chain': args.warmup,
              'draws_per_chain': args.draws, 'adapt_delta': args.adapt_delta,
              'max_treedepth': args.max_treedepth, 'chain_starts_mu_phi_sigma': CHAIN_STARTS,
              'thresholds': THRESHOLDS,
              'retry': {'adapt_delta': RETRY_ADAPT_DELTA, 'seed_offset': RETRY_SEED_OFFSET},
              'seed_rule': SEED_RULE, 'cmdstan_version': list(version) if version else None,
              'data_sha256': sha256(DATA), 'stan_sha256': sha256(STAN),
              'run_daily_nuts_sha256': sha256(Path(__file__)),
              'sv_common_sha256': sha256(ROOT / 'sv_common.py')}
    return json.loads(json.dumps(config))     # tuples become lists, exactly as they come back from disk


def write_manifest(output, config, args, rows):
    manifest = {'purpose': 'expanding-window one-day NUTS forecasts', 'exploratory_2024': True,
                'config': config, 'failure_policy': FAILURE_POLICY,
                'return_pct_includes_training_mean': True, 'temporary_chain_csvs_retained': False,
                'status_counts': dict(Counter(r['status'] for r in rows.values())),
                'environment': {'python': sys.version, 'platform': platform.platform(),
                                'parallel_chains': args.parallel_chains,
                                'updated_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}}
    write_atomic(output / 'run_metadata.json', json.dumps(manifest, indent=2))


def open_run(output, config, args):
    """Create the run folder, or check that an existing one has the same config. Returns saved rows."""
    rows = {}
    if output.exists():
        manifest = output / 'run_metadata.json'
        if not manifest.exists():
            raise FileExistsError(f'{output} exists without run_metadata.json; choose a new --run-name.')
        old = json.loads(manifest.read_text()).get('config', {})
        changed = sorted(k for k in config.keys() | old.keys() if config.get(k) != old.get(k))
        if changed:
            raise ValueError(f'{output} was made with different settings ({", ".join(changed)}). '
                             'Choose a new --run-name; one folder never mixes configurations.')
        summary = output / 'daily_summary.csv'
        if summary.exists():
            rows = {r['target_date']: r for r in pd.read_csv(summary).to_dict('records')}
    (output / 'draws').mkdir(parents=True, exist_ok=True)
    write_manifest(output, config, args, rows)
    return rows


# ---------------------------------------------------------------------------- command line
def choose_targets(test, dates, limit):
    if dates:
        selected = [pd.Timestamp(x) for x in dates.split(',')]
        if len(set(selected)) != len(selected):
            raise ValueError('Duplicate target date.')
        missing = set(selected) - set(test.date)
        if missing:
            raise ValueError(f'Target dates outside test period: {sorted(missing)}')
        return test[test.date.isin(selected)].copy()
    return test.iloc[:limit].copy() if limit else test.copy()


def parse_args(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--run-name', required=True)
    parser.add_argument('--profile', required=True, choices=['pilot', 'production'],
                        help='production enforces at least 4 chains and 1000 warmup + 1000 draws.')
    parser.add_argument('--dates', help='Comma-separated evaluation dates; default is full 2024 period.')
    parser.add_argument('--limit', type=int, help='First N evaluation dates.')
    parser.add_argument('--warmup', type=int, default=1000)
    parser.add_argument('--draws', type=int, default=1000)
    parser.add_argument('--chains', type=int, default=4)
    parser.add_argument('--parallel-chains', type=int, default=2)
    parser.add_argument('--adapt-delta', type=float, default=.95)
    parser.add_argument('--max-treedepth', type=int, default=12)
    args = parser.parse_args(argv)
    if not re.fullmatch(r'[A-Za-z0-9_-]+', args.run_name):
        raise ValueError('Unsafe run name.')
    if args.limit is not None and args.limit < 1:
        raise ValueError('--limit must be a positive number of dates.')
    if args.dates and args.limit:
        raise ValueError('Choose --dates or --limit.')
    if args.chains < 2 or min(args.warmup, args.draws) < 1:
        raise ValueError('Need at least two chains and positive iterations.')
    short = {k: getattr(args, k) for k, v in PRODUCTION_MIN.items() if getattr(args, k) < v}
    if args.profile == 'production' and short:
        raise ValueError(f'--profile production needs at least {PRODUCTION_MIN}; got {short}.')
    return args


def main(argv=None):
    args = parse_args(argv)
    train, test = validate_data(pd.read_csv(DATA))
    targets = choose_targets(test, args.dates, args.limit)
    if targets.empty:
        raise ValueError('No evaluation dates selected.')
    all_data = pd.concat([train, test], ignore_index=True).sort_values('date')
    output = RESULTS / args.run_name
    config = run_config(args)
    rows = open_run(output, config, args)
    done = {d for d, r in rows.items()
            if r['status'] != 'error' and (output / 'draws' / f'{d}.csv').exists()}
    model = CmdStanModel(stan_file=str(STAN))
    for row in targets.itertuples(index=False):
        day = row.date.strftime('%Y-%m-%d')
        if day in done:
            print(f'{day}: already done, skipped', flush=True)
            continue
        rows[day] = forecast_target(model, all_data, row, test.date.min(), args, output)
        ordered = sorted(rows.values(), key=lambda r: r['target_date'])
        write_atomic(output / 'daily_summary.csv', pd.DataFrame(ordered).to_csv(index=False))
        write_manifest(output, config, args, rows)
        r = rows[day]
        print(f"{day}: {r['status']} (attempt {r.get('attempt', '-')}) {r.get('fail_reasons') or ''}",
              flush=True)
    selected = set(targets.date.dt.strftime('%Y-%m-%d'))      # judge only the dates this command asked for
    bad = sorted(d for d, r in rows.items() if d in selected and r['status'] in ('fail', 'error'))
    if bad:
        raise SystemExit(f'{len(bad)} date(s) ended in fail/error, e.g. {bad[:5]}; see daily_summary.csv.')


if __name__ == '__main__':
    main()

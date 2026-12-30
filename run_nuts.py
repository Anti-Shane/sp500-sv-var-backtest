#!/usr/bin/env python3
"""Fit Gaussian SV with Stan NUTS and forecast from the last training day."""
import argparse
import json
import platform
import re
import sys
import time

import numpy as np
import pandas as pd
from cmdstanpy import CmdStanModel, cmdstan_version

from sv_common import (CHAIN_STARTS, DATA, PARAMS, ROOT, STAN, chain_inits, classify, ebfmi,
                       predict, sampler_diagnostics, sha256, validate_data)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--smoke', action='store_true', help='Short synthetic check, not research results.')
    parser.add_argument('--warmup', type=int, default=1000)
    parser.add_argument('--draws', type=int, default=1000)
    parser.add_argument('--chains', type=int, default=4)
    parser.add_argument('--parallel-chains', type=int, default=4)
    parser.add_argument('--adapt-delta', type=float, default=.95)
    parser.add_argument('--max-treedepth', type=int, default=12)
    parser.add_argument('--run-name', default=None,
                        help='Output subfolder under results (e.g. pilot); defaults to smoke/full.')
    args = parser.parse_args()
    if args.chains < 2 or args.draws < 1 or args.warmup < 1:
        raise ValueError('Need at least two chains and positive warmup and draws.')
    run_name = args.run_name or ('smoke' if args.smoke else 'full')
    if not re.fullmatch(r'[A-Za-z0-9_-]+', run_name):
        raise ValueError('Run name may contain only letters, numbers, underscore, and hyphen.')
    output = ROOT / 'results' / run_name
    output.mkdir(parents=True, exist_ok=True)
    if args.smoke:
        rng = np.random.default_rng(912)
        yy = rng.normal(size=100)
        train = pd.DataFrame({'date': pd.date_range('2020-01-01', periods=100), 'log_return_pct': yy})
        test = pd.DataFrame({'date': pd.date_range('2020-04-10', periods=10), 'log_return_pct': rng.normal(size=10)})
    else:
        train, test = validate_data(pd.read_csv(DATA))
    mean = train.log_return_pct.mean()
    values = (train.log_return_pct - mean).to_numpy()
    seed = 260104
    data = {'T':len(values), 'y':values}
    init = chain_inits(args.chains, len(values), np.random.default_rng(seed))
    print(f'Compiling model; dataset={len(train)} train, {len(test)} test', flush=True)
    start_compile = time.perf_counter()
    model = CmdStanModel(stan_file=str(STAN))
    compile_seconds = time.perf_counter() - start_compile
    print('Sampling...', flush=True)
    start = time.perf_counter()
    fit = model.sample(data=data, chains=args.chains, parallel_chains=args.parallel_chains,
        iter_warmup=args.warmup, iter_sampling=args.draws, seed=seed, inits=init,
        adapt_delta=args.adapt_delta, max_treedepth=args.max_treedepth,
        output_dir=str(output / 'chains'), show_progress=False, refresh=100)
    wall_seconds = time.perf_counter() - start
    summary = fit.summary()
    param = summary.loc[PARAMS].copy()
    param.to_csv(output / 'parameter_diagnostics.csv')
    sampler = fit.method_variables()
    diagnostics = sampler_diagnostics(summary, sampler, args.max_treedepth)
    status, reasons = classify(diagnostics)   # same failure-policy test as the daily runner; no retry here
    mu =fit.stan_variable('mu'); phi = fit.stan_variable('phi'); sigma = fit.stan_variable('sigma')
    h = fit.stan_variable('h')[:, -1]
    v, centered_y = predict(mu, phi, sigma, h, len(test), seed+1)
    returns = centered_y + mean
    np.savez_compressed(output / 'predictive_draws.npz',
        volatility_pct=v, return_pct=returns, dates=test.date.dt.strftime('%Y-%m-%d').to_numpy(dtype='U10'),
        forecast_origin=np.array(train.date.max().strftime('%Y-%m-%d')), training_mean_pct=np.array(mean))
    forecast = pd.DataFrame({'origin':train.date.max().strftime('%Y-%m-%d'),
        'date':test.date.dt.strftime('%Y-%m-%d').to_numpy(), 'horizon':np.arange(1,len(test)+1),
        'actual_return_pct':test.log_return_pct.to_numpy(), 'volatility_mean_pct':v.mean(axis=0),
        'volatility_q025_pct':np.quantile(v,.025,axis=0), 'volatility_q975_pct':np.quantile(v,.975,axis=0),
        'predictive_variance_pct2':np.mean(v*v,axis=0)})
    forecast.to_csv(output / 'forecast_summary.csv', index=False)
    metadata = {'run_type':'synthetic smoke test' if args.smoke else 'historical train and test',
        'python':sys.version, 'platform':platform.platform(), 'cmdstan_version':cmdstan_version(),
        'data_train_start':train.date.min().strftime('%Y-%m-%d'), 'data_train_end':train.date.max().strftime('%Y-%m-%d'),
        'n_train':len(train),'n_test':len(test),'train_mean_pct':float(mean),'seed':seed,
        'prediction_seed':seed+1, 'chains':args.chains,'warmup_per_chain':args.warmup,
        'draws_per_chain':args.draws,'parallel_chains':args.parallel_chains,'adapt_delta':args.adapt_delta,
        'max_treedepth':args.max_treedepth,'post_warmup_divergences':diagnostics['divergences'],
        'post_warmup_max_treedepth_hits':diagnostics['max_treedepth_hits'],
        'compile_or_load_wall_seconds':compile_seconds,
        'ebfmi_by_chain':ebfmi(sampler['energy__']), 'chain_starts_mu_phi_sigma':CHAIN_STARTS,
        'status':status, 'fail_reasons':reasons,
        'data_sha256':None if args.smoke else sha256(DATA), 'stan_sha256':sha256(STAN),
        'sample_wall_seconds_including_warmup':wall_seconds,
        'ess_over_total_sampling_wall_seconds':{k:float(param.loc[k,'ESS_bulk']/wall_seconds) for k in PARAMS}}
    (output / 'run_metadata.json').write_text(json.dumps(metadata,indent=2,default=str))
    print(param.to_string()); print(json.dumps(metadata,indent=2,default=str),flush=True)
    if status != 'ok':
        print(f'WARNING: status={status} ({", ".join(reasons)}); inspect diagnostics before using results.',
              flush=True)


if __name__ == '__main__':
    main()

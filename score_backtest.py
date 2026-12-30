#!/usr/bin/env python3
"""Score saved VaR thresholds or a fresh daily NUTS run against the same returns."""

import argparse
from pathlib import Path
from statistics import NormalDist

import matplotlib
import numpy as np
import pandas as pd

from sv_common import DATA, ROOT, validate_data

matplotlib.use('Agg')
import matplotlib.pyplot as plt


def score(forecasts, source, confidence):
    train, test = validate_data(pd.read_csv(DATA))
    historical = pd.concat([train, test], ignore_index=True)
    historical['prior_date'] = historical.date.shift()
    historical['prior_count'] = np.arange(len(historical))
    historical['prior_mean'] = historical.log_return_pct.expanding().mean().shift()
    # Center all of the latest 20 returns on the expanding mean at this origin.
    historical['prior_rms'] = [
        np.sqrt(np.mean((historical.log_return_pct.iloc[i - 20:i] - mean) ** 2))
        if i >= 20 else np.nan
        for i, mean in enumerate(historical.prior_mean)
    ]
    n = str(confidence)
    forecasts['target_date'] = pd.to_datetime(forecasts.target_date, errors='raise')
    if forecasts.empty or forecasts.target_date.duplicated().any():
        raise ValueError('Forecast dates must be nonempty and unique.')
    if not forecasts.target_date.isin(test.date).all():
        raise ValueError('At least one forecast date lies outside the 2024 test set.')
    if source == 'archive' and set(forecasts.target_date) != set(test.date):
        raise ValueError('The archive must cover the complete 2024 trading calendar.')
    scored = forecasts.merge(historical, left_on='target_date', right_on='date',
                             validate='one_to_one').sort_values('date')
    reference_benchmark = (
        NormalDist().inv_cdf(confidence / 100) * scored.prior_rms - scored.prior_mean
    )
    if source == 'archive':
        # The public chart exports thresholds rounded to 0.001 percentage points.
        benchmark = scored[f'benchmark_var_{n}_pct']
        if not np.allclose(benchmark, reference_benchmark, rtol=0, atol=.0005 + 1e-10):
            raise ValueError('Archived benchmark differs from the inputs beyond chart rounding.')
    else:
        if not scored.status.isin(['ok', 'warn']).all():
            raise ValueError('Resolve failed or errored NUTS fits before scoring the run.')
        if (not pd.to_datetime(scored.origin_date).equals(scored.prior_date) or
                not np.array_equal(scored.training_observations, scored.prior_count) or
                not np.allclose(scored.actual_return_pct, scored.log_return_pct, rtol=0, atol=1e-9) or
                not np.allclose(scored.training_mean_pct, scored.prior_mean, rtol=0, atol=1e-9) or
                not np.allclose(scored.benchmark_20d_rms_pct, scored.prior_rms, rtol=0, atol=1e-9)):
            raise ValueError('The forecast origins or market-data snapshot do not match.')
        benchmark = reference_benchmark

    out = pd.DataFrame({
        'date': scored.date,
        'actual_return_pct': scored.log_return_pct,
        'sv_var_pct': scored[f'var_{n}_pct'],
        'benchmark_var_pct': benchmark,
    })
    if not np.isfinite(out[['sv_var_pct', 'benchmark_var_pct']].to_numpy()).all():
        raise ValueError('Nonfinite VaR threshold.')
    alpha = 1 - confidence / 100
    for model in ('sv', 'benchmark'):
        error = out.actual_return_pct + out[f'{model}_var_pct']
        out[f'{model}_breach'] = error < 0
        out[f'{model}_loss'] = np.maximum(alpha * error, (alpha - 1) * error)
    out['loss_difference'] = out.sv_loss - out.benchmark_loss
    return out


def draw(scored, confidence, destination):
    fig, (thresholds, loss) = plt.subplots(2, 1, figsize=(10, 5.5), sharex=True,
                                           layout='constrained')
    thresholds.plot(scored.date, scored.sv_var_pct, color='#205683', label='Stochastic volatility')
    thresholds.plot(scored.date, scored.benchmark_var_pct, '--', color='#93653d',
                    label='20-day Gaussian benchmark')
    thresholds.set(ylabel='Loss threshold (%)', title=f'{confidence}% one-day VaR')
    thresholds.legend(frameon=False)
    loss.axhline(0, color='#8b9199', linewidth=1)
    loss.plot(scored.date, scored.loss_difference.cumsum(), color='#205683')
    loss.set(ylabel='Cumulative difference (pp)', xlabel='Target date',
             title='Quantile loss difference · SV minus benchmark')
    for axis in (thresholds, loss):
        axis.spines[['top', 'right']].set_visible(False)
        axis.grid(axis='y', alpha=.2)
    fig.savefig(destination, dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--forecasts', type=Path, help='Daily NUTS summary CSV. Default: archive.')
    parser.add_argument('--confidence', type=int, choices=[95, 99], default=99)
    parser.add_argument('--out-dir', type=Path, required=True)
    args = parser.parse_args()
    if args.forecasts is None and args.confidence != 99:
        parser.error('The archived threshold series is available at 99%.')
    source = 'archive' if args.forecasts is None else 'fresh run'
    input_path = args.forecasts or ROOT / 'reference/var99_2024.csv'
    scored = score(pd.read_csv(input_path), source, args.confidence)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    scored.to_csv(args.out_dir / 'daily_scores.csv', index=False)
    table = pd.DataFrame({
        'model': ['Stochastic volatility', '20-day Gaussian benchmark'],
        'days': len(scored),
        'breaches': [scored.sv_breach.sum(), scored.benchmark_breach.sum()],
        'mean_quantile_loss': [scored.sv_loss.mean(), scored.benchmark_loss.mean()],
    })
    table.to_csv(args.out_dir / 'metrics.csv', index=False)
    draw(scored, args.confidence, args.out_dir / 'backtest.png')
    print(f'{source}, {args.confidence}% VaR')
    print(table.to_string(index=False))


if __name__ == '__main__':
    main()

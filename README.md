# S&P 500 stochastic volatility and daily VaR

At each close, we asked how far the S&P 500 could fall the next trading day. This ESSEC–CentraleSupélec team project compares a Gaussian stochastic-volatility model with a 20-day Gaussian benchmark. I led model fitting and forecasting, wrote the initial R workflow, compared samplers at a fixed origin, and worked on the daily forecast handoff for independent risk validation.

[Portfolio case study](https://portfolio.chang-kong.xyz/volatility) · [Team presentation](https://portfolio.chang-kong.xyz/assets/research/sp500-team-slides.pdf)

![S&P 500 next-day 99% VaR thresholds, stochastic volatility and 20-day benchmark](assets/var_backtest_2024.webp)

## Results

| 2024 team backtest, 252 trading days | Stochastic volatility | 20-day benchmark |
| --- | ---: | ---: |
| 95% VaR breaches | 15 | 17 |
| 95% mean quantile loss | 0.1013 | 0.1029 |
| 99% VaR breaches | 4 | 7 |
| 99% mean quantile loss | 0.0312 | 0.0375 |

At 99%, mean quantile loss was 16.6% lower for SV in this sample. The improvement on July 24, August 5 and December 18 was larger than the net improvement for the year. On the other dates combined, the benchmark scored better. We inspected 2024 during development, so the annual comparison is exploratory. At a calibrated 99% threshold, the expected count is 2.52 breaches in 252 days.

[99% cumulative loss difference](assets/var-loss-99.webp) · [95% cumulative loss difference](assets/var-loss-95.webp) · [Archived 99% thresholds](reference/var99_2024.csv)

## Model and evaluation

The returns are close-to-close log changes in percentage points. At origin $T$ we center all available returns on their expanding mean $m_T$. The Gaussian model uses a stationary latent log-variance process:

$$
r_t-m_T=e^{h_t/2}\epsilon_t,\qquad
h_t=\mu+\phi(h_{t-1}-\mu)+\sigma\eta_t.
$$

The observation and state innovations are independent standard normals. The daily NUTS fit integrates the one-step predictive normal mixture over posterior simulations of the next volatility. The 20-day benchmark takes the root mean square of the latest 20 returns centered on the same $m_T$. We express VaR as a loss threshold $-q_\alpha$ for $\alpha=1-c$. A return below $q_\alpha$ is a breach. Quantile loss is $\rho_\alpha(u)=u(\alpha-\mathbf{1}\{u<0\})$ with $u=r_{T+1}-q_\alpha$.

The R prototype has both **fixed-origin** and **monthly-refresh** forecasts. Some monthly targets are several trading days ahead. The sampler comparison used the 29 December 2023 close and compared NUTS with Metropolis–Hastings within Gibbs at that origin. The **252-day daily backtest** fits with NUTS through the previous close at every target. [R monthly-refresh forecast](assets/r_monthly_forecast.png)

## Reproduce

Tested with R 4.6.1, quantmod 0.4.29, Python 3.14 and CmdStan 2.40.0. CmdStan requires a C++ toolchain and GNU Make. Run the commands from the repository root.

### Replay the archived 99% results

```bash
git clone https://github.com/Anti-Shane/sp500-sv-var-backtest.git
cd sp500-sv-var-backtest
Rscript -e 'install.packages("quantmod", repos = "https://cloud.r-project.org")'
Rscript r/01_prepare_data.R
Rscript r/02_check_data.R
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python score_backtest.py --out-dir results/archive-check
```

The downloader retrieves the Yahoo Finance `^GSPC` closing index, starting in December 2015 to calculate the first return. It writes the input locally and retains 2,012 training and 252 evaluation observations. SHA-256 of the original and the verified fresh CSV: `3bef671670bee9fcc74acbb6803bc69effd7d980f7fcf54db86a5c6c38124d48`. Data-vendor revisions or serialization differences can change the checksum. The index excludes dividends.

The replay checks the published benchmark thresholds against a fresh calculation and regenerates breaches, losses and the plot. The archived site values are rounded to 0.001 percentage points. The resulting 99% scores are 0.031228 and 0.037449, with 4 and 7 breaches. The table above reports the team’s aggregate values.

### Refit NUTS

```bash
python -c "from cmdstanpy import install_cmdstan; install_cmdstan(version='2.40.0')"
python run_daily_nuts.py --profile production --run-name first-origin \
  --dates 2024-01-02,2024-08-05,2024-12-18 --parallel-chains 4
python score_backtest.py --forecasts results/first-origin/daily_summary.csv \
  --out-dir results/first-origin-score
```

Omit `--dates` and use a distinct name such as `--run-name full-2024` to fit all 252 targets. The full refit can take hours. The runner records diagnostic failures, retries once under tighter sampler settings, and resumes completed targets only when its input and configuration fingerprints match. The scorer rejects failed fits and verifies cutoffs, training counts, centers and benchmark volatility. Use `--confidence 95` to score 95% VaR from a new NUTS run. The release checks include all 252 archived thresholds and a [fresh three-target fit](reference/three_origin_rerun.csv) with four chains per origin. The refitted thresholds can vary from the archived values with the numerical environment and Monte Carlo draws.

To revisit the R experiments, install `stochvol` and `coda` using CRAN, then run `Rscript r/03_fit_forecast.R` and `Rscript r/04_monthly_forecasts.R`. Their outputs go to `results/r/`. The standalone `run_nuts.py` reproduces the fixed-origin Python fit. To check the sampler utilities and date logic, install `pytest` and run `python -m pytest -q`.

## Files

- [Daily runner](run_daily_nuts.py) and [Stan model](sv_model.stan) for daily forecasts and diagnostics.
- [Scoring script](score_backtest.py) for archived or newly fitted forecasts.
- [R scripts](r/) for the input snapshot and the original forecast schedules.
- [Reference outputs](reference/) and [figures](assets/) for comparing a rerun with the reported results.

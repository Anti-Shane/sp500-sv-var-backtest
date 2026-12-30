# S&P 500 stochastic volatility and 99% VaR

A 252-trading-day exploratory backtest of one-day-ahead S&P 500 loss thresholds in 2024. The comparison uses a Gaussian stochastic-volatility model and a Gaussian benchmark fitted on the previous 20 returns. Both use the same information cutoff and the same historical mean at each forecast origin.

I led model fitting and forecasting, implemented the initial R workflow, and compared Metropolis–Hastings within Gibbs with NUTS at a fixed origin. The 252-day team backtest uses daily NUTS refits. [Portfolio case study](https://portfolio.chang-kong.xyz/volatility) · [Team presentation](https://portfolio.chang-kong.xyz/assets/research/sp500-team-slides.pdf)

## Method

The team used daily closing prices for the S&P 500 price index (Yahoo Finance, `^GSPC`). The initial fit uses 2016–2023. For each trading close $t$, compute percent log returns $r_i$ and their historical mean $\bar r_t$ through that close. The observation and latent state equations are

$$
r_i = \bar r_t + \exp(h_i/2)\,\varepsilon_i,
\qquad
h_i = \mu + \phi(h_{i-1}-\mu) + \sigma\,\eta_i,
$$

where $|\phi|<1$ and the innovations are independent standard normals. Propagate each posterior draw one trading day and take the 99th percentile of simulated losses $L_{t+1}=-r_{t+1}$. The benchmark uses the root mean square $s_{t,20}$ of the latest 20 centred returns and computes

$$
\operatorname{VaR}^{\mathrm{bench}}_{0.99,t+1}
= -\bar r_t + \Phi^{-1}(0.99)\,s_{t,20}.
$$

A breach occurs when realized loss exceeds the forecast threshold. The 99% pinball loss for a forecast $q$ and realized loss $L$ is

$$
\rho_{0.99}(L-q)
= \bigl(0.99-\mathbf{1}_{\{L<q\}}\bigr)(L-q).
$$

<!-- Reproduction checklist: record the parameter priors, starting-state distribution, chain settings, and random seeds. -->

## Results

| 2024 daily forecasts | Stochastic volatility (NUTS) | 20-day Gaussian benchmark |
| --- | ---: | ---: |
| 99% VaR breaches | 4 | 7 |
| Mean 99% quantile loss | 0.0312 | 0.0375 |

Using unrounded losses, the stochastic-volatility model had 16.6% lower mean 99% quantile loss. Three days accounted for more than the net improvement. At the single 29 December 2023 forecast origin, the 99% VaR estimates were 1.628% for MH within Gibbs and 1.645% for NUTS, within the comparison’s Monte Carlo tolerance. The team examined 2024 during development, so the annual result is exploratory.

[View the backtest visualization](https://portfolio.chang-kong.xyz/volatility)

<!-- Export the aligned 2024 VaR series to the following path, then uncomment the image.
![SV vs Benchmark VaR](assets/var_backtest_2024.png)
-->

## Repository layout

Scaffold for the reproducible release.

```text
sp500-sv-var-backtest/
├── data/                       # Frozen input and data contract
├── scripts/
│   ├── compare_samplers.R      # Single-origin MH-within-Gibbs and NUTS check
│   ├── backtest.R              # Expanding-window forecasts and scores
│   └── plot_backtest.R         # Forecast comparison figure
├── assets/
│   └── var_backtest_2024.png
├── renv.lock
└── README.md
```

## How to run

The command paths below are placeholders for the reproducible code release. Record the data provider and extraction date, include an exchange-calendar-aligned CSV with `date` and `close`, and pin R and CmdStan versions.

```sh
Rscript -e 'renv::restore()'
Rscript scripts/compare_samplers.R
Rscript scripts/backtest.R
Rscript scripts/plot_backtest.R
```

Export one row per trading date with the forecast origin, realized loss, both forecasts, breach flags, and quantile losses. Check that the scoring set has 252 rows, that each training window ends before the forecast date, and that both models have identical scoring dates.

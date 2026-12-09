# Empirical S&P 500 Monte Carlo DCA Portfolio Simulator

A quantitative finance simulation tool built in Python that estimates long-term portfolio growth under a Dollar-Cost Averaging (DCA) strategy using **30 years of empirical S&P 500 (`SPY`) total return data**.

## Overview

Unlike synthetic simulators that rely on arbitrary return assumptions, this project downloads historical daily closing prices of **SPDR S&P 500 ETF Trust (`SPY`)** via `yfinance` (1996–2026, adjusted for dividends and expense ratio), resamples them to month-end prices, and computes empirical monthly and annualized return and volatility parameters. Those empirical moments then drive **100,000 Monte Carlo paths** over a 40-year investment horizon.

## Key Features

- **Empirical Parameter Estimation:** Automatically fetches 30 years of `SPY` data, computes monthly arithmetic and geometric means, sample standard deviation (`ddof=1`), annualized CAGR, and annualized volatility ($\sigma \sqrt{12}$).
- **Monte Carlo DCA Engine:** Simulates 100,000 stochastic 480-month trajectories combining initial lump-sum capital (`$1,000`) with fixed monthly contributions (`$1,000`).
- **Risk & Distribution Analytics:** Evaluates terminal wealth percentiles (10th, 50th, 90th), mean vs. median skewness, nominal loss probability, and probability of reaching the `$5,000,000` target goal.
- **High-Resolution Visualizations:** Exports 300 DPI trajectory fan charts and 95th-percentile-scaled terminal wealth histograms using `matplotlib`.

## Empirical Inputs & Simulation Results (`SPY`, 1996–2026)

| Metric | Value |
| :--- | :--- |
| **Annual Arithmetic Return** | `10.87%` |
| **Annualized CAGR (Total Return)** | `10.15%` |
| **Annualized Volatility** | `15.21%` |
| **Monthly Mean / Std Dev** | `0.9060%` / `4.3921%` |
| **Total Invested Capital (40 yrs)** | `$481,000.00` |
| **Median Final Portfolio Value** | `~$6,070,000` |
| **10th – 90th Percentile Range** | `~$2.34M – $16.49M` |
| **Probability of Reaching `$5M` Goal** | `~59.8%` |
| **Probability of Nominal Loss** | `~0.01%` |

*(Exact values are printed to the console upon running `main.py` with `RANDOM_SEED = 33`).*

## Visualizations

### Portfolio Growth Trajectories (100 Sample Paths & Percentiles)
![Monte Carlo Trajectories](monte_carlo_trajectories.png)

### Distribution of Final Portfolio Values (Up to 95th Percentile)
![Final Portfolio Distribution](final_portfolio_distribution.png)

## Project Structure


sp500-monte-carlo-dca-simulator/
├── main.py                           # Modular data pipeline, Monte Carlo engine, and plotting
├── requirements.txt                  # Python package dependencies
├── monte_carlo_trajectories.png      # 300 DPI simulation paths chart
├── final_portfolio_distribution.png  # 300 DPI terminal wealth histogram
└── README.md                         # Project documentation

## Installation & Usage
git clone [https://github.com/jakubcwiek7/sp500-monte-carlo-dca-simulator.git](https://github.com/jakubcwiek7/sp500-monte-carlo-dca-simulator.git)
cd sp500-monte-carlo-dca-simulator
pip install -r requirements.txt
python main.py

```text

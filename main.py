import yfinance as yf
import numpy as np
import pandas as pd

TICKER = "SPY"  # S&P 500 index
START_DATE = "1996-01-01"
END_DATE = "2026-01-01"
INITIAL_INVESTMENT = 1_000
MONTHLY_CONTRIBUTION = 1_000
INVESTMENT_HORIZON_YEARS = 40
MONTHS_PER_YEAR = 12
NUM_SIMULATIONS = 10_000
TARGET_GOAL = 5_000_000
RANDOM_SEED = 33

np.random.seed(RANDOM_SEED)

market_df = yf.download(
    tickers=TICKER,
    start=START_DATE,
    end=END_DATE,
    auto_adjust=True,
    progress=False,
)

market_df.columns = market_df.columns.get_level_values(0)
daily_close = market_df["Close"]
monthly_close = daily_close.resample("ME").last()
monthly_returns = monthly_close.pct_change().dropna()

monthly_mean_returns = monthly_returns.mean()
monthly_geo_mean_returns = (
    1 + monthly_returns).prod() ** (1 / len(monthly_returns)) - 1
monthly_std_dev = monthly_returns.std(ddof=1)
annual_arithmetic_return = monthly_mean_returns * 12
annual_cagr = (1 + monthly_geo_mean_returns) ** 12 - 1
annual_volatility = monthly_std_dev * np.sqrt(12)

print(f"Annual Arithmetic Return: {annual_arithmetic_return:.2%}")
print(f"Annual CAGR: {annual_cagr:.2%}")
print(f"Annual Volatility: {annual_volatility:.2%}")
print(f"Monthly Mean Returns: {monthly_mean_returns:.4%}")
print(f"Monthly Geometric Mean Returns: {monthly_geo_mean_returns:.4%}")
print(f"Monthly Standard Deviation: {monthly_std_dev:.4%}")

total_months = INVESTMENT_HORIZON_YEARS * MONTHS_PER_YEAR

all_simulations = []
for _ in range(NUM_SIMULATIONS):
    sim_monthly_returns = np.random.normal(
        loc=monthly_mean_returns,
        scale=monthly_std_dev,
        size=total_months,
    )
    current_portfolio_value = INITIAL_INVESTMENT
    portfolio_history = [current_portfolio_value]
    for monthly_return in sim_monthly_returns:
        current_portfolio_value *= 1 + monthly_return
        current_portfolio_value += MONTHLY_CONTRIBUTION
        portfolio_history.append(current_portfolio_value)
    all_simulations.append(portfolio_history)
simulations_df = pd.DataFrame(all_simulations).T

final_portfolio_values = simulations_df.iloc[-1]
total_invested = INITIAL_INVESTMENT + MONTHLY_CONTRIBUTION * total_months
mean_final_value = final_portfolio_values.mean()
percentile_10 = np.percentile(final_portfolio_values, 10)
median_final_value = np.median(final_portfolio_values)
percentile_90 = np.percentile(final_portfolio_values, 90)
max_final_value = final_portfolio_values.max()
prob_reaching_target = (TARGET_GOAL <= final_portfolio_values).mean()
prob_of_loss = (final_portfolio_values < total_invested).mean()

print("\n--- Monte Carlo Simulation Results ---")
print(f"Total Invested: ${total_invested:,.2f}")
print(f"Mean Final Portfolio Value: ${mean_final_value:,.2f}")
print(f"10th Percentile Final Portfolio Value: ${percentile_10:,.2f}")
print(f"Median Final Portfolio Value: ${median_final_value:,.2f}")
print(f"90th Percentile Final Portfolio Value: ${percentile_90:,.2f}")
print(f"Maximum Final Portfolio Value: ${max_final_value:,.2f}")
print(f"Probability of Reaching Target Goal (${TARGET_GOAL:,.2f}): "
      f"{prob_reaching_target:.2%}")
print(f"Probability of Loss: {prob_of_loss:.2%}")
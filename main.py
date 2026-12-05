import yfinance as yf
import numpy as np

TICKER = "SPY"  # S&P 500 index
START_DATE = "1996-01-01"
END_DATE = "2026-01-01"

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


import yfinance as yf

TICKER = "^GSPC"  # S&P 500 index
START_DATE = "1996-01-01"
END_DATE = "2026-01-01"

market_df = yf.download(
    tickers=TICKER,
    start=START_DATE,
    end=END_DATE,
    auto_adjust=True,
    progress=False,
)

print(f"Data shape: {market_df.shape}")
print("\nFirst 5 rows:")
print(market_df.head())
print("\nLast 5 rows:")
print(market_df.tail())
print("\nDataFrame info:")
market_df.info()
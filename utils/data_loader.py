from pathlib import Path

import pandas as pd
import yfinance as yf


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
YFINANCE_CACHE_DIR = PROJECT_ROOT / ".cache" / "yfinance"


def download_stock_data(ticker, start_date, end_date):
    YFINANCE_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    yf.set_tz_cache_location(str(YFINANCE_CACHE_DIR))

    df = yf.download(ticker, start=start_date, end=end_date)
    if df.empty:
        raise RuntimeError(f"No stock data was downloaded for {ticker}. Check the yfinance error above.")

    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    df.reset_index(inplace=True)
    df.rename(columns={df.columns[0]: "Date"}, inplace=True)

    return df


if __name__ == "__main__":
    data = download_stock_data(
        ticker="AAPL",
        start_date="2020-01-01",
        end_date="2025-01-01"
    )

    print(data.head())

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    data.to_csv(DATA_DIR / "apple_stock.csv", index=False)

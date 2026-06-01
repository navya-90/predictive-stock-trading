import pandas as pd
import mplfinance as mpf

from utils.config import DATA_DIR


# Load data

df = pd.read_csv(DATA_DIR / "apple_stock.csv")


# Convert Date column to datetime
df["Date"] = pd.to_datetime(df["Date"])


# Set Date as index
df.set_index("Date", inplace=True)


# Keep only required columns
df = df[["Open", "High", "Low", "Close", "Volume"]]


# Plot candlestick chart
mpf.plot(
    df,
    type="candle",
    volume=True,
    figsize=(14, 8),
    title="Apple Candlestick Chart",
    style="yahoo",
    mav=(20, 50)
)
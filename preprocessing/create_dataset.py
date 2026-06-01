import pandas as pd
import sys

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

sys.path.insert(0, str(PROJECT_ROOT))

from indicators.moving_average import add_sma
from indicators.ema import add_ema
from indicators.rsi import add_rsi
from indicators.macd import add_macd
from indicators.bollinger import add_bollinger_bands

from utils.config import DATA_DIR


# Load stock data
df = pd.read_csv(DATA_DIR / "apple_stock.csv")


# Add indicators
df = add_sma(df, 20)
df = add_ema(df, 20)
df = add_rsi(df)
df = add_macd(df)
df = add_bollinger_bands(df)


# Create target column
df["Return"] = df["Close"].pct_change()

next_return = df["Return"].shift(-1)

df["Target"] = (next_return > 0).astype("Int64")
df.loc[next_return.isna(), "Target"] = pd.NA


# -------------------------------
# LAG FEATURES
# -------------------------------

df["Close_Lag_1"] = df["Close"].shift(1)

df["Close_Lag_2"] = df["Close"].shift(2)

df["Close_Lag_3"] = df["Close"].shift(3)

df["Volume_Lag_1"] = df["Volume"].shift(1)

df["RSI_Lag_1"] = df["RSI"].shift(1)


# Remove missing values
df.dropna(inplace=True)

df["Target"] = df["Target"].astype(int)


# Save processed dataset
df.to_csv(DATA_DIR / "processed_stock_data.csv", index=False)


print(df.head())

print("\nProcessed dataset saved successfully.")

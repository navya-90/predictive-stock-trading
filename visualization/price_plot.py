from pathlib import Path
import sys

import pandas as pd
import matplotlib.pyplot as plt


PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from indicators.moving_average import add_sma
from indicators.ema import add_ema
from indicators.rsi import add_rsi
from indicators.macd import add_macd
from indicators.bollinger import add_bollinger_bands


df = pd.read_csv(PROJECT_ROOT / "data" / "apple_stock.csv")
df["Date"] = pd.to_datetime(df["Date"])

df = add_sma(df, 20)
df = add_ema(df, 20)
df = add_rsi(df)
df = add_macd(df)
df = add_bollinger_bands(df)

# -------------------------------
# PRICE CHART
# -------------------------------

plt.figure(figsize=(14, 7))

plt.plot(df["Date"], df["Close"], label="Close Price")

plt.plot(df["Date"], df["SMA_20"], label="SMA 20")

plt.plot(df["Date"], df["EMA_20"], label="EMA 20")

plt.plot(df["Date"], df["Upper_Band"], linestyle="--")

plt.plot(df["Date"], df["Lower_Band"], linestyle="--")

plt.title("Apple Stock Analysis")

plt.xlabel("Date")
plt.ylabel("Price")

plt.legend()

plt.xticks(rotation=45)

plt.tight_layout()

plt.show()


# -------------------------------
# RSI CHART
# -------------------------------

plt.figure(figsize=(14, 4))

plt.plot(df["Date"], df["RSI"], label="RSI")

plt.axhline(70, linestyle="--")

plt.axhline(30, linestyle="--")

plt.title("RSI Indicator")

plt.xticks(rotation=45)

plt.legend()

plt.tight_layout()

plt.show()


# -------------------------------
# MACD CHART
# -------------------------------

plt.figure(figsize=(14, 4))

plt.plot(df["Date"], df["MACD"], label="MACD")

plt.plot(df["Date"], df["Signal_Line"], label="Signal Line")

plt.title("MACD Indicator")

plt.xticks(rotation=45)

plt.legend()

plt.tight_layout()

plt.show()

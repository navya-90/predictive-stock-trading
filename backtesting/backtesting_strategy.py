import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import sys

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression


# -------------------------------
# PROJECT ROOT
# -------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

sys.path.insert(0, str(PROJECT_ROOT))


from utils.config import DATA_DIR


# -------------------------------
# LOAD DATA
# -------------------------------

df = pd.read_csv(DATA_DIR / "processed_stock_data.csv")


# -------------------------------
# FEATURES
# -------------------------------

features = [
    "Open",
    "High",
    "Low",
    "Volume",

    "SMA_20",
    "EMA_20",
    "RSI",
    "MACD",
    "Signal_Line",

    "Close_Lag_1",
    "Close_Lag_2",
    "Close_Lag_3",

    "Volume_Lag_1",
    "RSI_Lag_1"
]

X = df[features]

y = df["Target"]


# -------------------------------
# TRAIN TEST SPLIT
# -------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    shuffle=False
)


# -------------------------------
# SCALING
# -------------------------------

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)

X_test_scaled = scaler.transform(X_test)


# -------------------------------
# MODEL
# -------------------------------

model = LogisticRegression()

model.fit(X_train_scaled, y_train)


# -------------------------------
# PREDICTIONS
# -------------------------------

predictions = model.predict(X_test_scaled)


# -------------------------------
# TEST DATAFRAME
# -------------------------------

test_df = df.iloc[len(X_train):].copy()

test_df["Prediction"] = predictions


# -------------------------------
# STRATEGY RETURNS
# -------------------------------

# If prediction = 1:
# take market return
#
# If prediction = 0:
# stay out of market

test_df["Strategy_Return"] = np.where(
    test_df["Prediction"] == 1,
    test_df["Return"],
    0
)


# -------------------------------
# CUMULATIVE RETURNS
# -------------------------------

test_df["Market_Cumulative"] = (
    1 + test_df["Return"]
).cumprod()


test_df["Strategy_Cumulative"] = (
    1 + test_df["Strategy_Return"]
).cumprod()


# -------------------------------
# FINAL RETURNS
# -------------------------------

market_return = (
    test_df["Market_Cumulative"].iloc[-1] - 1
) * 100


strategy_return = (
    test_df["Strategy_Cumulative"].iloc[-1] - 1
) * 100


print("\nBacktesting Results")

print(f"Market Return   : {market_return:.2f}%")

print(f"Strategy Return : {strategy_return:.2f}%")


# -------------------------------
# VISUALIZATION
# -------------------------------

plt.figure(figsize=(14, 7))

plt.plot(
    test_df["Market_Cumulative"].values,
    label="Buy & Hold"
)

plt.plot(
    test_df["Strategy_Cumulative"].values,
    label="ML Strategy"
)

plt.title("Strategy Backtest")

plt.xlabel("Time")

plt.ylabel("Portfolio Growth")

plt.legend()

plt.tight_layout()

plt.show()
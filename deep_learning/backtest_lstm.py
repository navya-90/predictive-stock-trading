import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import sys

from pathlib import Path

from sklearn.preprocessing import MinMaxScaler

import sys
from pathlib import Path

PROJECT_ROOT = Path.cwd().parent

sys.path.insert(0, str(PROJECT_ROOT))
from validation.model_validator import build_lstm_model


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
    "Close",
    "Volume",
    "RSI",
    "MACD",
    "Signal_Line"
]


data = df[features].values

target = df["Target"].values


# -------------------------------
# NORMALIZATION
# -------------------------------

scaler = MinMaxScaler()

data_scaled = scaler.fit_transform(data)


# -------------------------------
# SEQUENCE CREATION
# -------------------------------

SEQUENCE_LENGTH = 10

X = []

y = []


for i in range(SEQUENCE_LENGTH, len(data_scaled)):

    X.append(data_scaled[i - SEQUENCE_LENGTH:i])

    y.append(target[i])


X = np.array(X)

y = np.array(y)


# -------------------------------
# TRAIN TEST SPLIT
# -------------------------------

split_index = int(len(X) * 0.8)

X_train = X[:split_index]

X_test = X[split_index:]

y_train = y[:split_index]

y_test = y[split_index:]


# -------------------------------
# MODEL
# -------------------------------

model = build_lstm_model(
    (
        X_train.shape[1],
        X_train.shape[2]
    ),
    lstm_units_1=64,
    lstm_units_2=32
)


# -------------------------------
# TRAINING
# -------------------------------

model.fit(
    X_train,
    y_train,
    epochs=5,
    batch_size=32,
    validation_data=(X_test, y_test),
    verbose=1
)


# -------------------------------
# PREDICTIONS
# -------------------------------

predictions_prob = model.predict(X_test)

predictions = (
    predictions_prob > 0.5
).astype(int).flatten()


# -------------------------------
# TEST DATAFRAME
# -------------------------------

test_df = df.iloc[
    split_index + SEQUENCE_LENGTH:
].copy()

test_df = test_df.iloc[:len(predictions)]

test_df["Prediction"] = predictions


# -------------------------------
# STRATEGY RETURNS
# -------------------------------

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
# FINAL PERFORMANCE
# -------------------------------

market_return = (
    test_df["Market_Cumulative"].iloc[-1] - 1
) * 100


strategy_return = (
    test_df["Strategy_Cumulative"].iloc[-1] - 1
) * 100


print("\nLSTM Backtesting Results")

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
    label="LSTM Strategy"
)

plt.title("LSTM Strategy Backtest")

plt.xlabel("Time")

plt.ylabel("Portfolio Growth")

plt.legend()

plt.tight_layout()

plt.show()
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import sys

from pathlib import Path

from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

import os

print(os.getcwd())

import sys
from pathlib import Path

PROJECT_ROOT = Path.cwd().parent

sys.path.insert(0, str(PROJECT_ROOT))

print(PROJECT_ROOT)

from validation.model_validator import build_lstm_model, validate_lstm_model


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


print("X_train shape:", X_train.shape)

print("X_test shape:", X_test.shape)



print("\nLSTM Hyperparameter Tuning")

best_f1 = 0

best_params = None


configs = [

    {
        "epochs": 5,
        "batch_size": 32,
        "units_1": 32,
        "units_2": 16
    },

    {
        "epochs": 10,
        "batch_size": 32,
        "units_1": 64,
        "units_2": 32
    },

    {
        "epochs": 10,
        "batch_size": 64,
        "units_1": 64,
        "units_2": 32
    }
]


for config in configs:

    print("\nTesting Configuration")

    print(config)

    metrics = validate_lstm_model(
        X_train,
        y_train,

        n_splits=3,

        epochs=config["epochs"],

        batch_size=config["batch_size"],

        lstm_units_1=config["units_1"],

        lstm_units_2=config["units_2"]
    )

    if metrics["f1"] > best_f1:

        best_f1 = metrics["f1"]

        best_params = config


print("\nBest Configuration")

print(best_params)

print(f"Best F1: {best_f1:.4f}")
# -------------------------------
# MODEL
# -------------------------------

model = build_lstm_model(

    (
        X_train.shape[1],
        X_train.shape[2]
    ),

    lstm_units_1=best_params["units_1"],

    lstm_units_2=best_params["units_2"]
)


# -------------------------------
# TRAINING
# -------------------------------

history = model.fit(
    X_train,
    y_train,
    epochs=best_params["epochs"],
    batch_size=best_params["batch_size"],
    validation_data=(X_test, y_test)
)


# -------------------------------
# PREDICTIONS
# -------------------------------

predictions = model.predict(X_test)

predictions = (predictions > 0.5).astype(int)


# -------------------------------
# EVALUATION
# -------------------------------

accuracy = accuracy_score(y_test, predictions)

precision = precision_score(y_test, predictions)

recall = recall_score(y_test, predictions)

f1 = f1_score(y_test, predictions)


print("\nLSTM Evaluation")

print(f"Accuracy  : {accuracy:.4f}")

print(f"Precision : {precision:.4f}")

print(f"Recall    : {recall:.4f}")

print(f"F1 Score  : {f1:.4f}")


# -------------------------------
# VISUALIZATION
# -------------------------------

plt.figure(figsize=(14, 5))

plt.plot(
    y_test,
    label="Actual Direction"
)

plt.plot(
    predictions,
    label="Predicted Direction"
)

plt.title("LSTM Market Direction Prediction")

plt.xlabel("Time")

plt.ylabel("Direction")

plt.legend()

plt.tight_layout()

plt.show()

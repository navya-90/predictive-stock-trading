import pandas as pd
import sys
import matplotlib.pyplot as plt

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


from validation.model_validator import (
    validate_regression_model
)

import numpy as np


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
# FEATURE SELECTION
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
    "Signal_Line"
]

X = df[features]

y = df["Target"]


# -------------------------------
# TRAIN TEST SPLIT
# -------------------------------

split_index = int(len(X) * 0.8)

X_train = X.iloc[:split_index]
X_test = X.iloc[split_index:]

y_train = y.iloc[:split_index]
y_test = y.iloc[split_index:]


# -------------------------------
# SCALING
# -------------------------------

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)

X_test_scaled = scaler.transform(X_test)


# -------------------------------
# VALIDATION
#-------------------------------
model = LinearRegression()

print(
    "\nTime Series Validation"
)

validate_regression_model(
    model,
    X_train,
    y_train
)


# -------------------------------
# MODEL TRAINING
# -------------------------------


model.fit(X_train_scaled, y_train)


# -------------------------------
# PREDICTIONS
# -------------------------------

predictions = model.predict(X_test_scaled)


# -------------------------------
# EVALUATION
# -------------------------------

mae = mean_absolute_error(y_test, predictions)

rmse = np.sqrt(mean_squared_error(y_test, predictions))

r2 = r2_score(y_test, predictions)


print("\nModel Evaluation")

print(f"MAE  : {mae:.2f}")

print(f"RMSE : {rmse:.2f}")

print(f"R2   : {r2:.4f}")


# -------------------------------
# VISUALIZATION
# -------------------------------

plt.figure(figsize=(14, 7))

plt.plot(
    y_test.values,
    label="Actual Price"
)

plt.plot(
    predictions,
    label="Predicted Price"
)

plt.title("Actual vs Predicted Stock Prices")

plt.xlabel("Time")

plt.ylabel("Price")

plt.legend()

plt.tight_layout()

plt.show()

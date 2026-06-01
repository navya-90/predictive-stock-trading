import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import sys

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from xgboost import XGBRegressor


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

model = XGBRegressor(
    n_estimators=500,
    learning_rate=0.05,
    max_depth=6,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42
)


# -------------------------------
# TRAINING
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


print("\nXGBoost Evaluation")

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

plt.title("XGBoost Predictions")

plt.xlabel("Time")

plt.ylabel("Price")

plt.legend()

plt.tight_layout()

plt.show()
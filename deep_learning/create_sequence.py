import pandas as pd
import numpy as np
import sys

from pathlib import Path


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


# -------------------------------
# TARGET
# -------------------------------

target = df["Target"].values


# -------------------------------
# SEQUENCE CREATION
# -------------------------------

SEQUENCE_LENGTH = 20

X = []
y = []


for i in range(SEQUENCE_LENGTH, len(data)):

    X.append(data[i - SEQUENCE_LENGTH:i])

    y.append(target[i])


X = np.array(X)

y = np.array(y)


print("X shape:", X.shape)

print("y shape:", y.shape)
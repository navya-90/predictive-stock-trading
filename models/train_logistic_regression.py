import pandas as pd
import matplotlib.pyplot as plt
import sys

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

from validation.model_validator import (
    validate_classification_model
)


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
# MODEL
# -------------------------------

model = LogisticRegression(
    max_iter=1000
)

print(
    "\nTime Series Validation"
)

validate_classification_model(
    model,
    X_train,
    y_train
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

accuracy = accuracy_score(y_test, predictions)

precision = precision_score(y_test, predictions)

recall = recall_score(y_test, predictions)

f1 = f1_score(y_test, predictions)


print("\nClassification Evaluation")

print(f"Accuracy  : {accuracy:.4f}")

print(f"Precision : {precision:.4f}")

print(f"Recall    : {recall:.4f}")

print(f"F1 Score  : {f1:.4f}")


# -------------------------------
# CONFUSION MATRIX
# -------------------------------

cm = confusion_matrix(y_test, predictions)

print("\nConfusion Matrix")

print(cm)


# -------------------------------
# VISUALIZATION
# -------------------------------

plt.figure(figsize=(14, 5))

plt.plot(
    y_test.values,
    label="Actual Direction"
)

plt.plot(
    predictions,
    label="Predicted Direction"
)

plt.title("Market Direction Prediction")

plt.xlabel("Time")

plt.ylabel("Direction")

plt.legend()

plt.tight_layout()

plt.show()

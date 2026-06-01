import numpy as np

from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler

from sklearn.metrics import (
    r2_score,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

from keras.models import Sequential
from keras.layers import (
    LSTM,
    Dense,
    Dropout
)


def validate_regression_model(
        model,
        X,
        y,
        n_splits=5
):
    tscv = TimeSeriesSplit(
        n_splits=n_splits
    )

    scores = []

    for fold, (train_idx, val_idx) in enumerate(
            tscv.split(X),
            start=1
    ):

        X_train = X.iloc[train_idx]
        X_val = X.iloc[val_idx]

        y_train = y.iloc[train_idx]
        y_val = y.iloc[val_idx]

        scaler = StandardScaler()

        X_train_scaled = scaler.fit_transform(
            X_train
        )

        X_val_scaled = scaler.transform(
            X_val
        )

        model.fit(
            X_train_scaled,
            y_train
        )

        predictions = model.predict(
            X_val_scaled
        )

        score = r2_score(
            y_val,
            predictions
        )

        scores.append(score)

        print(
            f"Fold {fold} R² = {score:.4f}"
        )

    print(
        f"\nAverage R² = {np.mean(scores):.4f}"
    )

    return np.mean(scores)



def validate_classification_model(
        model,
        X,
        y,
        n_splits=5
):

    tscv = TimeSeriesSplit(
        n_splits=n_splits
    )

    accuracy_scores = []
    precision_scores = []
    recall_scores = []
    f1_scores = []

    for fold, (train_idx, val_idx) in enumerate(
            tscv.split(X),
            start=1
    ):

        X_train = X.iloc[train_idx]
        X_val = X.iloc[val_idx]

        y_train = y.iloc[train_idx]
        y_val = y.iloc[val_idx]

        scaler = StandardScaler()

        X_train_scaled = scaler.fit_transform(
            X_train
        )

        X_val_scaled = scaler.transform(
            X_val
        )

        model.fit(
            X_train_scaled,
            y_train
        )

        predictions = model.predict(
            X_val_scaled
        )

        accuracy = accuracy_score(
            y_val,
            predictions
        )

        precision = precision_score(
            y_val,
            predictions,
            zero_division=0
        )

        recall = recall_score(
            y_val,
            predictions,
            zero_division=0
        )

        f1 = f1_score(
            y_val,
            predictions,
            zero_division=0
        )

        accuracy_scores.append(accuracy)
        precision_scores.append(precision)
        recall_scores.append(recall)
        f1_scores.append(f1)

        print(f"\nFold {fold}")

        print(f"Accuracy  : {accuracy:.4f}")
        print(f"Precision : {precision:.4f}")
        print(f"Recall    : {recall:.4f}")
        print(f"F1 Score  : {f1:.4f}")

    print("\nAverage Metrics")

    print(
        f"Accuracy  : {np.mean(accuracy_scores):.4f}"
    )

    print(
        f"Precision : {np.mean(precision_scores):.4f}"
    )

    print(
        f"Recall    : {np.mean(recall_scores):.4f}"
    )

    print(
        f"F1 Score  : {np.mean(f1_scores):.4f}"
    )

    return {
        "accuracy": np.mean(accuracy_scores),
        "precision": np.mean(precision_scores),
        "recall": np.mean(recall_scores),
        "f1": np.mean(f1_scores)
    }



def build_lstm_model(
        input_shape,
        lstm_units_1=64,
        lstm_units_2=32,
        dropout_rate=0.2
):

    model = Sequential()

    model.add(
        LSTM(
            lstm_units_1,
            return_sequences=True,
            input_shape=input_shape
        )
    )

    model.add(
        Dropout(dropout_rate)
    )

    model.add(
        LSTM(
            lstm_units_2
        )
    )

    model.add(
        Dropout(dropout_rate)
    )

    model.add(
        Dense(
            1,
            activation="sigmoid"
        )
    )

    model.compile(
        optimizer="adam",
        loss="binary_crossentropy",
        metrics=["accuracy"]
    )

    return model




def validate_lstm_model(
        X,
        y,
        n_splits=3,
        epochs=10,
        batch_size=32,
        lstm_units_1=64,
        lstm_units_2=32
):
    tscv = TimeSeriesSplit(
        n_splits=n_splits
    )
    accuracy_scores = []
    f1_scores = []

    for fold, (train_idx, val_idx) in enumerate(
        tscv.split(X),
        start=1
    ):
        X_train = X[train_idx]
        X_val = X[val_idx]

        y_train = y[train_idx]
        y_val = y[val_idx]

        model = build_lstm_model(
            (
                X_train.shape[1],
                X_train.shape[2]
            ),
            lstm_units_1=lstm_units_1,
            lstm_units_2=lstm_units_2
        )

        model.fit(
            X_train,
            y_train,
            epochs=epochs,
            batch_size=batch_size,
            verbose=0
        )

        predictions = model.predict(
            X_val,
            verbose=0
        )

        predictions = (
            predictions > 0.5
        ).astype(int)

        accuracy = accuracy_score(
            y_val,
            predictions
        )

        f1 = f1_score(
            y_val,
            predictions,
            zero_division=0
        )

        accuracy_scores.append(
            accuracy
        )

        f1_scores.append(
            f1
        )

        print(
            f"\nFold {fold}"
        )

        print(
            f"Accuracy : {accuracy:.4f}"
        )

        print(
            f"F1 Score : {f1:.4f}"
        )


    print(
      "\nAverage Metrics"
    )

    print(
      f"Accuracy : {np.mean(accuracy_scores):.4f}"
    )

    print(
       f"F1 Score : {np.mean(f1_scores):.4f}"
    )

    return {
        "accuracy": np.mean(accuracy_scores),
        "f1": np.mean(f1_scores)
    }
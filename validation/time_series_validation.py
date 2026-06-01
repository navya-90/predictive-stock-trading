from sklearn.model_selection import TimeSeriesSplit

split_index = int(len(X) * 0.8)

X_train_full = X.iloc[:split_index]
X_test_final = X.iloc[split_index:]

y_train_full = y.iloc[:split_index]
y_test_final = y.iloc[split_index:]

tscv = TimeSeriesSplit(
    n_splits=5
)

r2_scores = []

for fold, (train_idx, val_idx) in enumerate(
    tscv.split(X_train_full),
    start=1
):

    X_train = X_train_full.iloc[train_idx]
    X_val = X_train_full.iloc[val_idx]

    y_train = y_train_full.iloc[train_idx]
    y_val = y_train_full.iloc[val_idx]

    scaler = StandardScaler()

    X_train_scaled = scaler.fit_transform(X_train)

    X_val_scaled = scaler.transform(X_val)

    model = LinearRegression()

    model.fit(
        X_train_scaled,
        y_train
    )

    predictions = model.predict(
        X_val_scaled
    )

    r2 = r2_score(
        y_val,
        predictions
    )

    r2_scores.append(r2)

    print(
        f"Fold {fold} R²: {r2:.4f}"
    )


print(
    f"\nAverage R²: {np.mean(r2_scores):.4f}"
)
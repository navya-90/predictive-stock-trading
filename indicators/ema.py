def add_ema(df, window=20):
    df[f"EMA_{window}"] = df["Close"].ewm(
        span=window,
        adjust=False
    ).mean()

    return df
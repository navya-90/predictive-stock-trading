def add_macd(df):

    ema_12 = df["Close"].ewm(span=12, adjust=False).mean()

    ema_26 = df["Close"].ewm(span=26, adjust=False).mean()

    df["MACD"] = ema_12 - ema_26

    df["Signal_Line"] = df["MACD"].ewm(
        span=9,
        adjust=False
    ).mean()

    return df
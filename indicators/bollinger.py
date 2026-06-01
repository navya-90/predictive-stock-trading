def add_bollinger_bands(df, window=20):

    sma = df["Close"].rolling(window=window).mean()

    std = df["Close"].rolling(window=window).std()

    df["Upper_Band"] = sma + (2 * std)

    df["Lower_Band"] = sma - (2 * std)

    return df
# Stock Price Prediction & Algorithmic Trading System

## Overview

This project implements an end-to-end quantitative financial forecasting and backtesting pipeline using Machine Learning and Deep Learning techniques.

The system predicts next-day stock market direction using technical indicators and historical market data, then evaluates trading performance through backtesting on unseen historical periods.

---

## Features

### Data Collection & Processing

* Historical stock data acquisition
* Data cleaning and preprocessing
* Feature engineering for financial time series

### Technical Indicators

Implemented multiple market indicators:

* RSI (Relative Strength Index)
* MACD (Moving Average Convergence Divergence)
* Signal Line
* SMA (Simple Moving Average)
* EMA (Exponential Moving Average)
* Bollinger Bands
* Lag Features

### Machine Learning Models

#### Regression Models

* Linear Regression
* Random Forest Regressor
* XGBoost Regressor

#### Classification Models

* Logistic Regression
* LSTM Neural Network

### Model Evaluation

#### Regression Metrics

* MAE
* RMSE
* R² Score

#### Classification Metrics

* Accuracy
* Precision
* Recall
* F1 Score

### Time Series Validation

Implemented walk-forward validation using:

* TimeSeriesSplit
* Chronological Train/Test Split
* Look-ahead Bias Prevention

### Backtesting Engine

Simulates trading performance using model predictions and compares strategy returns against a buy-and-hold benchmark.

---

## Project Structure

```text
stock-price-prediction/

├── data/
│   ├── raw_stock_data.csv
│   └── processed_stock_data.csv
│
├── preprocessing/
│   ├── feature_engineering.py
│   └── technical_indicators.py
│
├── models/
│   ├── train_linear_regression.py
│   ├── train_random_forest.py
│   ├── train_xgboost.py
│   └── train_logistic_regression.py
│
├── deep_learning/
│   ├── train_lstm.py
│   └── backtest_lstm.py
│
├── validation/
│   └── model_validator.py
│
├── visualization/
│   ├── candlestick_chart.py
│   └── technical_indicator_plots.py
│
├── utils/
│   └── config.py
│
├── README.md
└── requirements.txt
```

---

## Technologies Used

* Python
* Pandas
* NumPy
* Matplotlib
* Scikit-Learn
* TensorFlow / Keras
* XGBoost

---

## LSTM Model

The deep learning pipeline uses:

* Stacked LSTM Architecture
* Dropout Regularization
* Binary Classification for Market Direction Prediction
* Sequence-Based Learning

Best performing configuration:

* Sequence Length: 10
* LSTM Units: 64 → 32
* Batch Size: 32
* Epochs: 10

---

## Time-Series Validation

To avoid look-ahead bias:

* Chronological train-test split
* Walk-forward validation using TimeSeriesSplit
* No random shuffling of observations

---

## Backtesting Strategy

Trading Rules:

* Predict UP → Enter Position
* Predict DOWN → Stay in Cash

Performance is evaluated against a buy-and-hold benchmark using cumulative returns.

---

## Future Improvements

* Transformer-based forecasting models
* Sharpe Ratio evaluation
* Transaction cost modeling
* Maximum drawdown analysis
* Multi-stock portfolio backtesting
* Sentiment analysis integration
* Hyperparameter optimization using Optuna

---

"""Configuration for FinBERT-BiLSTM project."""

import os

# Paths
PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(PROJECT_DIR, "data")
MODEL_DIR = os.path.join(PROJECT_DIR, "saved_models")
RESULTS_DIR = os.path.join(PROJECT_DIR, "results")

# Data settings
BTC_TICKER = "BTC-USD"
ETH_TICKER = "ETH-USD"
START_DATE = "2023-01-01"
END_DATE = "2024-08-08"  # ~585 days from Jan 1, 2023

# Model hyperparameters
EPOCHS = 100
SEQUENCE_LENGTH = 10
LEARNING_RATE = 0.02
BATCH_SIZE = 32

# BTC LSTM architecture
BTC_LSTM_UNITS = [50, 30, 20]
# ETH LSTM architecture
ETH_LSTM_UNITS = [55, 25, 20]
# Bi-LSTM architecture (same for both BTC and ETH)
BILSTM_UNITS = [55, 25, 20]

# Data split
TRAIN_RATIO = 0.85
VAL_RATIO = 0.15  # of training set

# Trading strategy
INITIAL_CAPITAL = 100_000
BTC_BUY_THRESHOLD = 0.030
BTC_SELL_THRESHOLD = -0.010
ETH_BUY_THRESHOLD = 0.025
ETH_SELL_THRESHOLD = -0.015
BTC_TRANSACTION_RATE = 0.0001
ETH_TRANSACTION_RATE = 0.003

# Future prediction
FORECAST_HORIZON = 30

# FinBERT model
FINBERT_MODEL = "ProsusAI/finbert"

# Device
DEVICE = "cuda"  # will fall back to cpu if unavailable

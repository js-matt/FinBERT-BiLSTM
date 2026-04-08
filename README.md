# FinBERT-BiLSTM: Cryptocurrency Price Prediction

Implementation and independent backtest of the paper:

> **FinBERT-BiLSTM: A Deep Learning Model for Predicting Volatile Cryptocurrency Market Prices Using Market Sentiment Dynamics**
> ([arXiv:2411.12748](https://arxiv.org/abs/2411.12748))

## Overview

This project reproduces the paper's experiments and adds a rigorous backtesting framework to verify its claims. The paper proposes using FinBERT sentiment analysis combined with BiLSTM networks to predict BTC and ETH prices.

### Models Implemented

| Model | Architecture | Input |
|---|---|---|
| LSTM | 3-layer stacked LSTM → Dense(1) | Price only |
| FinBERT-LSTM | 3-layer stacked LSTM → Dense(1) | Price + Sentiment |
| Bi-LSTM | 3-layer stacked BiLSTM → Dense(1) | Price only |
| FinBERT-Bi-LSTM | 3-layer stacked BiLSTM → Dense(1) | Price + Sentiment |

### Prediction Tasks (from paper)

1. **Intra-day** (Algorithm 1) — Predict today's price from past prices + current sentiment
2. **One-day-ahead** (Algorithm 2) — Predict tomorrow's price from past prices + previous sentiment
3. **Trading strategy** (Algorithm 3) — Buy/sell/hold based on one-day-ahead predictions
4. **Future MDT** (Algorithm 4) — Predict next 30 days using Maximum Data Training
5. **Future VET** (Algorithm 5) — Predict next 30 days using Validation-Enhanced Training

## Project Structure

```
finBert-bilstm/
├── config.py                 # Hyperparameters and settings
├── data_collection.py        # Fetch prices from CryptoCompare API
├── sentiment_analysis.py     # FinBERT sentiment analyzer wrapper
├── models.py                 # LSTM and BiLSTM model architectures
├── training.py               # Training pipeline and all 5 algorithms
├── trading_strategy.py       # Trading simulation (Algorithm 3)
├── visualization.py          # Plotting utilities
├── main.py                   # Run paper experiments
├── backtest.py               # Independent backtesting framework
├── requirements.txt          # Python dependencies
├── data/                     # Downloaded price datasets
├── saved_models/             # Trained model checkpoints
└── results/                  # Output plots, metrics, reports
```

## Setup

```bash
pip install -r requirements.txt
```

Requires Python 3.10+ and optionally a CUDA-capable GPU (falls back to CPU).

## Usage

### Reproduce Paper Experiments

```bash
# Run all experiments for BTC
python main.py --crypto BTC

# Run all experiments for ETH
python main.py --crypto ETH

# Run a specific task
python main.py --crypto BTC --task intraday
python main.py --crypto BTC --task oneday
python main.py --crypto BTC --task future_mdt
python main.py --crypto BTC --task future_vet

# Run everything
python main.py --crypto all --task all
```

### Run Backtest (Verify Paper Claims)

```bash
# Backtest BTC
python backtest.py --crypto BTC

# Backtest ETH
python backtest.py --crypto ETH

# Both
python backtest.py --crypto all

# Customize walk-forward parameters
python backtest.py --crypto BTC --step 30 --epochs 50
```

## Backtest Framework

The backtest (`backtest.py`) goes beyond the paper's evaluation and tests its claims rigorously:

| Test | Purpose |
|---|---|
| Walk-forward evaluation | 12-fold expanding window (no look-ahead bias) |
| Baseline comparisons | Naive (last price), SMA-10, Drift model |
| Diebold-Mariano test | Statistical significance vs Naive baseline |
| Directional accuracy | Can models predict price direction (up/down)? |
| Binomial test | Is directional accuracy better than random (50%)? |
| Trading with slippage | Realistic execution costs (5 bps slippage + fees) |
| Risk-adjusted metrics | Sharpe, Sortino, Max Drawdown, Calmar ratio |
| Buy-and-hold benchmark | Does active trading beat simply holding? |

## Backtest Results

### Paper Claims Verification (BTC)

| Claim | Verdict | Evidence |
|---|---|---|
| FinBERT models outperform plain models | Weak / Inconclusive | +0.3% accuracy (synthetic sentiment) |
| BiLSTM outperforms LSTM | Weak / Inconclusive | +0.4% accuracy |
| Models outperform simple baselines | **NOT SUPPORTED** | Naive baseline (98.3%) beats all models (best: 96.6%) |
| Trading strategy is profitable | **SUPPORTED** (BTC) | All 4 models profitable (+7% to +17%), beating buy-and-hold |

### Key Finding

The MAPE-based "accuracy" metric used in the paper is misleading for financial time series. Because crypto prices are highly autocorrelated, a trivial Naive forecast (tomorrow = today) achieves higher accuracy than all deep learning models. The Diebold-Mariano test confirms all models are **statistically significantly worse** than Naive (p < 0.001).

No model predicts price **direction** (up/down) better than a coin flip — directional accuracy ranges from 42–48% across all models and baselines.

## Data Source

Prices are fetched from the [CryptoCompare API](https://min-api.cryptocompare.com/) (free, no API key required). The default date range is 2023-01-01 to 2024-08-08 (~586 days), matching the paper.

> **Note:** Sentiment scores are currently synthetic (autocorrelated random noise). The paper used real crypto news headlines analyzed through FinBERT, but this dataset is not publicly available. The `sentiment_analysis.py` module is ready to process real news data if available.

## Configuration

Key hyperparameters in `config.py`:

| Parameter | Value | Description |
|---|---|---|
| `EPOCHS` | 100 | Training epochs |
| `SEQUENCE_LENGTH` | 10 | Input window size |
| `LEARNING_RATE` | 0.02 | Adam optimizer LR |
| `TRAIN_RATIO` | 0.85 | Train/test split |
| `FORECAST_HORIZON` | 30 | Future prediction days |
| `BTC_LSTM_UNITS` | [50, 30, 20] | BTC LSTM layer sizes |
| `ETH_LSTM_UNITS` | [55, 25, 20] | ETH LSTM layer sizes |
| `BILSTM_UNITS` | [55, 25, 20] | BiLSTM layer sizes |

## References

- Paper: [arXiv:2411.12748](https://arxiv.org/abs/2411.12748)
- FinBERT: [ProsusAI/finbert](https://huggingface.co/ProsusAI/finbert)

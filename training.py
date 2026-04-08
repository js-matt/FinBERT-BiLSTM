"""
Training and evaluation pipeline.

Implements:
- Data preprocessing (MinMaxScaler, sequence creation)
- Training with validation (early saving of best model)
- Intra-day prediction (Algorithm 1)
- One-day-ahead prediction (Algorithm 2)
- Future m-day prediction with MDT (Algorithm 4) and VET (Algorithm 5)
- Evaluation metrics: MAE, MAPE, Accuracy
"""

import os
import copy
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import MinMaxScaler
from tqdm import tqdm

from models import build_model
from config import (
    EPOCHS, SEQUENCE_LENGTH, LEARNING_RATE, BATCH_SIZE,
    TRAIN_RATIO, VAL_RATIO, DEVICE, MODEL_DIR, FORECAST_HORIZON,
    BTC_LSTM_UNITS, ETH_LSTM_UNITS, BILSTM_UNITS,
)


def get_device():
    if torch.cuda.is_available():
        return torch.device(DEVICE)
    return torch.device("cpu")


# ─── Metrics ───────────────────────────────────────────────────────────────

def compute_metrics(actual: np.ndarray, predicted: np.ndarray) -> dict:
    """Compute MAE, MAPE, and Accuracy."""
    mae = np.mean(np.abs(actual - predicted))
    mape = np.mean(np.abs((actual - predicted) / actual)) * 100
    accuracy = 100 - mape
    return {"MAE": mae, "MAPE": mape, "Accuracy": accuracy}


# ─── Sequence creation (Procedures 1, 2) ──────────────────────────────────

def create_sequences_with_current_sentiment(prices: np.ndarray, sentiment: np.ndarray, seq_len: int):
    """
    Procedure 1: Seq_With_Cur_Sent
    Creates sequences of `seq_len` prices, appends current-day sentiment as feature.
    Target is the current day's price.
    """
    X, y = [], []
    for i in range(seq_len, len(prices)):
        # Price window: days i-seq_len to i-1
        seq = prices[i - seq_len:i].reshape(-1, 1)
        # Append current-day sentiment to each time step as a second feature
        sent = np.full((seq_len, 1), sentiment[i])
        features = np.hstack([seq, sent])
        X.append(features)
        y.append(prices[i])
    return np.array(X), np.array(y)


def create_sequences_with_prev_sentiment(prices: np.ndarray, sentiment: np.ndarray, seq_len: int):
    """
    Procedure 2: Seq_With_Prev_Sent
    Same as Procedure 1 but uses previous day's sentiment.
    """
    X, y = [], []
    for i in range(seq_len, len(prices)):
        seq = prices[i - seq_len:i].reshape(-1, 1)
        sent = np.full((seq_len, 1), sentiment[i - 1])
        features = np.hstack([seq, sent])
        X.append(features)
        y.append(prices[i])
    return np.array(X), np.array(y)


def create_sequences_no_sentiment(prices: np.ndarray, seq_len: int):
    """Create sequences without sentiment (for plain LSTM/Bi-LSTM)."""
    X, y = [], []
    for i in range(seq_len, len(prices)):
        seq = prices[i - seq_len:i].reshape(-1, 1)
        X.append(seq)
        y.append(prices[i])
    return np.array(X), np.array(y)


# ─── Training ─────────────────────────────────────────────────────────────

def train_model(
    model: nn.Module,
    X_train: np.ndarray, y_train: np.ndarray,
    X_val: np.ndarray, y_val: np.ndarray,
    epochs: int, lr: float, device: torch.device,
    batch_size: int = BATCH_SIZE,
) -> tuple:
    """
    Train model with validation. Returns (best_model_state, train_losses, val_losses).
    """
    model = model.to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    train_ds = TensorDataset(
        torch.FloatTensor(X_train), torch.FloatTensor(y_train).unsqueeze(1)
    )
    val_ds = TensorDataset(
        torch.FloatTensor(X_val), torch.FloatTensor(y_val).unsqueeze(1)
    )
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    best_val_loss = float("inf")
    best_state = None
    train_losses, val_losses = [], []

    for epoch in tqdm(range(epochs), desc="Training"):
        # Train
        model.train()
        epoch_loss = 0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            pred = model(xb)
            loss = criterion(pred, yb)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item() * xb.size(0)
        train_losses.append(epoch_loss / len(train_ds))

        # Validate
        model.eval()
        val_loss = 0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                pred = model(xb)
                val_loss += criterion(pred, yb).item() * xb.size(0)
        val_losses.append(val_loss / len(val_ds))

        if val_losses[-1] < best_val_loss:
            best_val_loss = val_losses[-1]
            best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    return model, train_losses, val_losses


def predict(model: nn.Module, X: np.ndarray, device: torch.device) -> np.ndarray:
    """Generate predictions."""
    model.eval()
    with torch.no_grad():
        tensor = torch.FloatTensor(X).to(device)
        preds = model(tensor).cpu().numpy().flatten()
    return preds


# ─── Procedure 3: Pred_Next_M_Days ────────────────────────────────────────

def predict_next_m_days(
    model: nn.Module, prices_normalized: np.ndarray,
    seq_len: int, m: int, device: torch.device,
    input_size: int = 1
) -> np.ndarray:
    """
    Procedure 3: Iteratively predict the next m days.
    Uses the last seq_len prices as initial input.
    """
    model.eval()
    predictions = []
    input_seq = prices_normalized[-seq_len:].copy()

    for _ in range(m):
        if input_size == 1:
            x = input_seq.reshape(1, seq_len, 1)
        else:
            # For FinBERT models, pad with zero sentiment (unavailable for future)
            x = np.hstack([input_seq.reshape(-1, 1), np.zeros((seq_len, 1))])
            x = x.reshape(1, seq_len, 2)

        with torch.no_grad():
            tensor = torch.FloatTensor(x).to(device)
            pred = model(tensor).cpu().numpy().flatten()[0]

        predictions.append(pred)
        input_seq = np.append(input_seq[1:], pred)

    return np.array(predictions)


# ─── Main experiment runners ──────────────────────────────────────────────

class Experiment:
    """Runs all prediction experiments for a given cryptocurrency."""

    def __init__(self, crypto: str, dataset_path: str):
        self.crypto = crypto
        self.device = get_device()
        print(f"\nUsing device: {self.device}")

        # Load data
        df = pd.read_csv(dataset_path, index_col=0, parse_dates=True)
        self.prices = df["Close"].values.astype(np.float32)
        self.sentiment = df["FinBERT_Score"].values.astype(np.float32)

        # Architecture selection
        if crypto == "BTC":
            self.lstm_units = BTC_LSTM_UNITS
        else:
            self.lstm_units = ETH_LSTM_UNITS
        self.bilstm_units = BILSTM_UNITS

        # Split data
        n = len(self.prices)
        split = int(n * TRAIN_RATIO)
        self.train_prices = self.prices[:split]
        self.test_prices = self.prices[split:]
        self.train_sentiment = self.sentiment[:split]
        self.test_sentiment = self.sentiment[split:]

        # Further split training into sub-train and validation
        n_train = len(self.train_prices)
        val_split = int(n_train * (1 - VAL_RATIO))
        self.subtrain_prices = self.train_prices[:val_split]
        self.val_prices = self.train_prices[val_split:]
        self.subtrain_sentiment = self.train_sentiment[:val_split]
        self.val_sentiment = self.train_sentiment[val_split:]

        print(f"[{crypto}] Total: {n}, Train: {split} (SubTrain: {val_split}, Val: {len(self.val_prices)}), Test: {n - split}")

    def _normalize(self, train, *others):
        """Fit MinMaxScaler on train, transform all."""
        scaler = MinMaxScaler()
        train_norm = scaler.fit_transform(train.reshape(-1, 1)).flatten()
        others_norm = [scaler.transform(o.reshape(-1, 1)).flatten() for o in others]
        return scaler, train_norm, others_norm

    def run_intraday(self) -> dict:
        """Algorithm 1: Intra-day price prediction for all 4 models."""
        print(f"\n{'='*60}")
        print(f"  [{self.crypto}] INTRA-DAY PRICE PREDICTION")
        print(f"{'='*60}")

        scaler, subtrain_n, (val_n, test_n) = self._normalize(
            self.subtrain_prices, self.val_prices, self.test_prices
        )

        results = {}
        seq_len = SEQUENCE_LENGTH

        model_configs = [
            ("LSTM", "lstm", self.lstm_units, False),
            ("FinBERT-LSTM", "lstm", self.lstm_units, True),
            ("Bi-LSTM", "bilstm", self.bilstm_units, False),
            ("FinBERT-Bi-LSTM", "bilstm", self.bilstm_units, True),
        ]

        for name, mtype, units, use_sent in model_configs:
            print(f"\n--- {name} ---")
            input_size = 2 if use_sent else 1

            if use_sent:
                X_sub, y_sub = create_sequences_with_current_sentiment(subtrain_n, self.subtrain_sentiment, seq_len)
                X_val, y_val = create_sequences_with_current_sentiment(val_n, self.val_sentiment, seq_len)
                X_test, y_test = create_sequences_with_current_sentiment(test_n, self.test_sentiment, seq_len)
            else:
                X_sub, y_sub = create_sequences_no_sentiment(subtrain_n, seq_len)
                X_val, y_val = create_sequences_no_sentiment(val_n, seq_len)
                X_test, y_test = create_sequences_no_sentiment(test_n, seq_len)

            model = build_model(mtype, input_size, units)
            model, t_loss, v_loss = train_model(
                model, X_sub, y_sub, X_val, y_val, EPOCHS, LEARNING_RATE, self.device
            )

            preds_norm = predict(model, X_test, self.device)
            preds = scaler.inverse_transform(preds_norm.reshape(-1, 1)).flatten()
            actual = scaler.inverse_transform(y_test.reshape(-1, 1)).flatten()

            metrics = compute_metrics(actual, preds)
            results[name] = {"metrics": metrics, "predictions": preds, "actual": actual,
                             "train_loss": t_loss, "val_loss": v_loss}
            print(f"  MAE: {metrics['MAE']:.2f}, MAPE: {metrics['MAPE']:.4f}%, Accuracy: {metrics['Accuracy']:.2f}%")

        return results

    def run_one_day_ahead(self) -> dict:
        """Algorithm 2: One-day-ahead price prediction."""
        print(f"\n{'='*60}")
        print(f"  [{self.crypto}] ONE-DAY-AHEAD PRICE PREDICTION")
        print(f"{'='*60}")

        scaler, subtrain_n, (val_n, test_n) = self._normalize(
            self.subtrain_prices, self.val_prices, self.test_prices
        )

        results = {}
        seq_len = SEQUENCE_LENGTH

        model_configs = [
            ("LSTM", "lstm", self.lstm_units, False),
            ("FinBERT-LSTM", "lstm", self.lstm_units, True),
            ("Bi-LSTM", "bilstm", self.bilstm_units, False),
            ("FinBERT-Bi-LSTM", "bilstm", self.bilstm_units, True),
        ]

        for name, mtype, units, use_sent in model_configs:
            print(f"\n--- {name} ---")
            input_size = 2 if use_sent else 1

            if use_sent:
                # Train/val with current-day sentiment
                X_sub, y_sub = create_sequences_with_current_sentiment(subtrain_n, self.subtrain_sentiment, seq_len)
                X_val, y_val = create_sequences_with_current_sentiment(val_n, self.val_sentiment, seq_len)
                # Test with PREVIOUS-day sentiment (Algorithm 2 key difference)
                X_test, y_test = create_sequences_with_prev_sentiment(test_n, self.test_sentiment, seq_len)
            else:
                X_sub, y_sub = create_sequences_no_sentiment(subtrain_n, seq_len)
                X_val, y_val = create_sequences_no_sentiment(val_n, seq_len)
                X_test, y_test = create_sequences_no_sentiment(test_n, seq_len)

            model = build_model(mtype, input_size, units)
            model, t_loss, v_loss = train_model(
                model, X_sub, y_sub, X_val, y_val, EPOCHS, LEARNING_RATE, self.device
            )

            preds_norm = predict(model, X_test, self.device)
            preds = scaler.inverse_transform(preds_norm.reshape(-1, 1)).flatten()
            actual = scaler.inverse_transform(y_test.reshape(-1, 1)).flatten()

            metrics = compute_metrics(actual, preds)
            results[name] = {"metrics": metrics, "predictions": preds, "actual": actual,
                             "train_loss": t_loss, "val_loss": v_loss}
            print(f"  MAE: {metrics['MAE']:.2f}, MAPE: {metrics['MAPE']:.4f}%, Accuracy: {metrics['Accuracy']:.2f}%")

        return results

    def run_future_mdt(self, m: int = FORECAST_HORIZON) -> dict:
        """Algorithm 4: Future m-day prediction using Maximum Data Training."""
        print(f"\n{'='*60}")
        print(f"  [{self.crypto}] FUTURE {m}-DAY PREDICTION (MDT)")
        print(f"{'='*60}")

        # Use all training data (no validation split)
        test_start = len(self.prices) - m
        train_all = self.prices[:test_start]
        test_actual = self.prices[test_start:test_start + m]
        train_sentiment = self.sentiment[:test_start]

        scaler = MinMaxScaler()
        train_norm = scaler.fit_transform(train_all.reshape(-1, 1)).flatten()

        results = {}
        seq_len = SEQUENCE_LENGTH

        model_configs = [
            ("LSTM", "lstm", self.lstm_units, False),
            ("FinBERT-LSTM", "lstm", self.lstm_units, True),
            ("Bi-LSTM", "bilstm", self.bilstm_units, False),
            ("FinBERT-Bi-LSTM", "bilstm", self.bilstm_units, True),
        ]

        for name, mtype, units, use_sent in model_configs:
            print(f"\n--- {name} ---")
            input_size = 2 if use_sent else 1

            if use_sent:
                X_train, y_train = create_sequences_with_current_sentiment(train_norm, train_sentiment, seq_len)
            else:
                X_train, y_train = create_sequences_no_sentiment(train_norm, seq_len)

            model = build_model(mtype, input_size, units)

            # For MDT, train without validation - use a small portion as pseudo-val
            n = len(X_train)
            pseudo_split = int(n * 0.9)
            model, t_loss, v_loss = train_model(
                model, X_train[:pseudo_split], y_train[:pseudo_split],
                X_train[pseudo_split:], y_train[pseudo_split:],
                EPOCHS, LEARNING_RATE, self.device
            )

            # Predict next m days iteratively
            preds_norm = predict_next_m_days(model, train_norm, seq_len, m, self.device, input_size)
            preds = scaler.inverse_transform(preds_norm.reshape(-1, 1)).flatten()

            metrics = compute_metrics(test_actual, preds)
            results[name] = {"metrics": metrics, "predictions": preds, "actual": test_actual}
            print(f"  MAE: {metrics['MAE']:.2f}, MAPE: {metrics['MAPE']:.4f}%, Accuracy: {metrics['Accuracy']:.2f}%")

        return results

    def run_future_vet(self, m: int = FORECAST_HORIZON) -> dict:
        """Algorithm 5: Future m-day prediction using Validation-Enhanced Training."""
        print(f"\n{'='*60}")
        print(f"  [{self.crypto}] FUTURE {m}-DAY PREDICTION (VET)")
        print(f"{'='*60}")

        # Split: train -> subtrain + val(m days) -> test(m days)
        test_start = len(self.prices) - m
        val_start = test_start - m
        train_data = self.prices[:val_start]
        val_data = self.prices[val_start:test_start]
        test_actual = self.prices[test_start:test_start + m]
        train_sent = self.sentiment[:val_start]

        scaler_train = MinMaxScaler()
        train_norm = scaler_train.fit_transform(train_data.reshape(-1, 1)).flatten()

        scaler_val = MinMaxScaler()
        val_norm = scaler_val.fit_transform(val_data.reshape(-1, 1)).flatten()

        results = {}
        seq_len = SEQUENCE_LENGTH

        model_configs = [
            ("LSTM", "lstm", self.lstm_units, False),
            ("FinBERT-LSTM", "lstm", self.lstm_units, True),
            ("Bi-LSTM", "bilstm", self.bilstm_units, False),
            ("FinBERT-Bi-LSTM", "bilstm", self.bilstm_units, True),
        ]

        for name, mtype, units, use_sent in model_configs:
            print(f"\n--- {name} ---")
            input_size = 2 if use_sent else 1

            if use_sent:
                X_train, y_train = create_sequences_with_current_sentiment(train_norm, train_sent, seq_len)
            else:
                X_train, y_train = create_sequences_no_sentiment(train_norm, seq_len)

            model = build_model(mtype, input_size, units)
            model = model.to(self.device)
            criterion = nn.MSELoss()
            optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

            train_ds = TensorDataset(
                torch.FloatTensor(X_train), torch.FloatTensor(y_train).unsqueeze(1)
            )
            train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)

            best_val_mae = float("inf")
            best_state = None

            for epoch in tqdm(range(EPOCHS), desc=f"VET {name}"):
                model.train()
                for xb, yb in train_loader:
                    xb, yb = xb.to(self.device), yb.to(self.device)
                    optimizer.zero_grad()
                    loss = criterion(model(xb), yb)
                    loss.backward()
                    optimizer.step()

                # Validate using Pred_Next_M_Days on validation set
                model.eval()
                val_preds_norm = predict_next_m_days(model, train_norm, seq_len, m, self.device, input_size)
                val_preds = scaler_train.inverse_transform(val_preds_norm.reshape(-1, 1)).flatten()
                val_mae = np.mean(np.abs(val_data - val_preds))

                if val_mae < best_val_mae:
                    best_val_mae = val_mae
                    best_state = copy.deepcopy(model.state_dict())

            model.load_state_dict(best_state)

            # Predict test: use val data as the launch point
            combined = np.concatenate([train_norm, val_norm])
            preds_norm = predict_next_m_days(model, combined, seq_len, m, self.device, input_size)
            preds = scaler_train.inverse_transform(preds_norm.reshape(-1, 1)).flatten()

            metrics = compute_metrics(test_actual, preds)
            results[name] = {"metrics": metrics, "predictions": preds, "actual": test_actual}
            print(f"  MAE: {metrics['MAE']:.2f}, MAPE: {metrics['MAPE']:.4f}%, Accuracy: {metrics['Accuracy']:.2f}%")

        return results

"""
Comprehensive backtesting framework to verify the paper's claims.

Tests performed:
1. Walk-forward (expanding window) evaluation — more realistic than a single split
2. Directional accuracy — can the model predict price direction?
3. Baseline comparisons — Naive (last-price), SMA, drift model
4. Diebold-Mariano test — statistical significance of forecast differences
5. Realistic trading simulation — with transaction costs, slippage
6. Risk-adjusted metrics — Sharpe, Sortino, max drawdown, Calmar, win rate
7. Buy-and-hold benchmark — compare active strategy vs simple holding
"""

import os
import copy
import json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import MinMaxScaler
from scipy import stats as sp_stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import (
    DATA_DIR, RESULTS_DIR, DEVICE, EPOCHS, SEQUENCE_LENGTH, LEARNING_RATE,
    BATCH_SIZE, BTC_LSTM_UNITS, ETH_LSTM_UNITS, BILSTM_UNITS,
    INITIAL_CAPITAL, BTC_BUY_THRESHOLD, BTC_SELL_THRESHOLD,
    BTC_TRANSACTION_RATE, ETH_BUY_THRESHOLD, ETH_SELL_THRESHOLD,
    ETH_TRANSACTION_RATE, FORECAST_HORIZON,
)
from models import build_model
from training import (
    create_sequences_no_sentiment, create_sequences_with_current_sentiment,
    create_sequences_with_prev_sentiment, compute_metrics,
)


def get_device():
    return torch.device(DEVICE if torch.cuda.is_available() else "cpu")


# ═══════════════════════════════════════════════════════════════════════════
# 1. BASELINE MODELS
# ═══════════════════════════════════════════════════════════════════════════

def naive_forecast(prices: np.ndarray) -> np.ndarray:
    """Predict tomorrow's price = today's price (random walk baseline)."""
    return prices[:-1].copy()


def sma_forecast(prices: np.ndarray, window: int = 10) -> np.ndarray:
    """Predict tomorrow's price = SMA of last `window` days."""
    preds = []
    for i in range(window, len(prices)):
        preds.append(prices[i - window:i].mean())
    return np.array(preds)


def drift_forecast(prices: np.ndarray, window: int = 10) -> np.ndarray:
    """Predict tomorrow's price using last price + average drift."""
    preds = []
    for i in range(window, len(prices)):
        avg_change = np.mean(np.diff(prices[i - window:i]))
        preds.append(prices[i - 1] + avg_change)
    return np.array(preds)


# ═══════════════════════════════════════════════════════════════════════════
# 2. STATISTICAL TESTS
# ═══════════════════════════════════════════════════════════════════════════

def diebold_mariano_test(e1: np.ndarray, e2: np.ndarray, h: int = 1) -> dict:
    """
    Diebold-Mariano test for equal predictive accuracy.

    H0: Two forecasts have equal accuracy (mean loss differential = 0).
    Uses squared error as loss function.

    Args:
        e1: Forecast errors from model 1
        e2: Forecast errors from model 2
        h: Forecast horizon (for HAC correction)

    Returns:
        dict with DM statistic, p-value, and interpretation
    """
    d = e1 ** 2 - e2 ** 2
    n = len(d)
    d_bar = d.mean()

    # Newey-West style autocovariance for h-step ahead
    gamma_0 = np.var(d, ddof=1)
    autocovariances = 0.0
    for k in range(1, h):
        gamma_k = np.cov(d[k:], d[:-k])[0, 1] if len(d[k:]) > 1 else 0.0
        autocovariances += 2 * gamma_k

    var_d = (gamma_0 + autocovariances) / n
    if var_d <= 0:
        return {"dm_stat": 0.0, "p_value": 1.0, "significant": False, "interpretation": "Variance non-positive; test inconclusive"}

    dm_stat = d_bar / np.sqrt(var_d)
    p_value = 2 * (1 - sp_stats.norm.cdf(abs(dm_stat)))

    return {
        "dm_stat": round(dm_stat, 4),
        "p_value": round(p_value, 4),
        "significant": p_value < 0.05,
        "interpretation": (
            f"Model 1 significantly {'worse' if dm_stat > 0 else 'better'} (p={p_value:.4f})"
            if p_value < 0.05
            else f"No significant difference (p={p_value:.4f})"
        ),
    }


# ═══════════════════════════════════════════════════════════════════════════
# 3. DIRECTIONAL ACCURACY
# ═══════════════════════════════════════════════════════════════════════════

def directional_accuracy(actual: np.ndarray, predicted: np.ndarray) -> dict:
    """
    Compute directional accuracy: fraction of times the model correctly
    predicts whether price goes UP or DOWN relative to previous day.
    """
    actual_dir = np.sign(np.diff(actual))
    pred_dir = np.sign(np.diff(predicted))

    n = len(actual_dir)
    correct = np.sum(actual_dir == pred_dir)
    da = correct / n * 100

    # Binomial test: is DA significantly better than 50% (random guessing)?
    p_value = sp_stats.binomtest(correct, n, 0.5, alternative="greater").pvalue

    return {
        "directional_accuracy_pct": round(da, 2),
        "correct": int(correct),
        "total": n,
        "p_value_vs_random": round(p_value, 4),
        "significant_vs_random": p_value < 0.05,
    }


# ═══════════════════════════════════════════════════════════════════════════
# 4. RISK-ADJUSTED TRADING METRICS
# ═══════════════════════════════════════════════════════════════════════════

def compute_trading_metrics(equity_curve: np.ndarray) -> dict:
    """
    Compute risk-adjusted performance metrics from an equity curve.
    """
    returns = np.diff(equity_curve) / equity_curve[:-1]
    returns = returns[np.isfinite(returns)]

    if len(returns) < 2:
        return {"sharpe": 0, "sortino": 0, "max_drawdown_pct": 0, "calmar": 0}

    # Annualized (252 trading days)
    ann_factor = np.sqrt(252)
    mean_ret = np.mean(returns)
    std_ret = np.std(returns, ddof=1)
    sharpe = (mean_ret / std_ret * ann_factor) if std_ret > 0 else 0.0

    # Sortino (downside deviation)
    downside = returns[returns < 0]
    downside_std = np.std(downside, ddof=1) if len(downside) > 1 else 1e-8
    sortino = (mean_ret / downside_std * ann_factor)

    # Max Drawdown
    cumulative = np.cumprod(1 + returns)
    running_max = np.maximum.accumulate(cumulative)
    drawdowns = (cumulative - running_max) / running_max
    max_dd = abs(drawdowns.min()) * 100

    # Calmar ratio (annualized return / max drawdown)
    ann_return = mean_ret * 252
    calmar = (ann_return / (max_dd / 100)) if max_dd > 0 else 0.0

    # Win rate
    win_rate = np.sum(returns > 0) / len(returns) * 100 if len(returns) > 0 else 0.0

    # Total return
    total_return = (equity_curve[-1] / equity_curve[0] - 1) * 100

    return {
        "total_return_pct": round(total_return, 2),
        "sharpe_ratio": round(sharpe, 4),
        "sortino_ratio": round(sortino, 4),
        "max_drawdown_pct": round(max_dd, 2),
        "calmar_ratio": round(calmar, 4),
        "win_rate_pct": round(win_rate, 2),
        "annualized_return_pct": round(ann_return * 100, 2),
        "annualized_volatility_pct": round(std_ret * ann_factor * 100, 2),
    }


def backtest_trading_strategy(
    actual_prices: np.ndarray,
    predicted_prices: np.ndarray,
    buy_threshold: float,
    sell_threshold: float,
    transaction_rate: float,
    slippage_bps: float = 5.0,
    initial_capital: float = INITIAL_CAPITAL,
) -> dict:
    """
    Realistic trading backtest with slippage and equity curve tracking.
    """
    capital = initial_capital
    holdings = 0.0
    equity_curve = [initial_capital]
    trades = []

    for i in range(1, len(actual_prices)):
        prev_price = actual_prices[i - 1]
        predicted_price = predicted_prices[i]
        price_change_ratio = (predicted_price - prev_price) / prev_price

        # Apply slippage to execution price
        slippage_mult = slippage_bps / 10_000

        if price_change_ratio > buy_threshold and capital > 0:
            exec_price = prev_price * (1 + slippage_mult)  # buy at slightly higher price
            amount = capital / exec_price * (1 - transaction_rate)
            holdings += amount
            trades.append({"day": i, "action": "BUY", "price": exec_price, "amount": amount})
            capital = 0

        elif price_change_ratio < sell_threshold and holdings > 0:
            exec_price = prev_price * (1 - slippage_mult)  # sell at slightly lower price
            proceeds = holdings * exec_price * (1 - transaction_rate)
            trades.append({"day": i, "action": "SELL", "price": exec_price, "amount": holdings})
            capital += proceeds
            holdings = 0

        # Record equity = cash + mark-to-market holdings
        equity = capital + holdings * actual_prices[i]
        equity_curve.append(equity)

    equity_curve = np.array(equity_curve)
    final_value = equity_curve[-1]

    # Buy-and-hold benchmark
    bh_shares = initial_capital / actual_prices[0]
    bh_equity = bh_shares * actual_prices
    bh_metrics = compute_trading_metrics(bh_equity)

    strategy_metrics = compute_trading_metrics(equity_curve)

    return {
        "strategy": {
            "initial_capital": initial_capital,
            "final_value": round(final_value, 2),
            "profit": round(final_value - initial_capital, 2),
            "num_trades": len(trades),
            "trades": trades,
            "equity_curve": equity_curve,
            **strategy_metrics,
        },
        "buy_and_hold": {
            "final_value": round(bh_equity[-1], 2),
            "profit": round(bh_equity[-1] - initial_capital, 2),
            **bh_metrics,
        },
        "outperforms_bh": final_value > bh_equity[-1],
    }


# ═══════════════════════════════════════════════════════════════════════════
# 5. WALK-FORWARD EVALUATION
# ═══════════════════════════════════════════════════════════════════════════

def _train_and_predict_fold(
    model_type: str, units: list, input_size: int,
    X_train: np.ndarray, y_train: np.ndarray,
    X_test: np.ndarray, device: torch.device,
    epochs: int = 50, lr: float = 0.02,
) -> np.ndarray:
    """Train model on a fold and return test predictions (normalized)."""
    model = build_model(model_type, input_size, units).to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    train_ds = TensorDataset(
        torch.FloatTensor(X_train), torch.FloatTensor(y_train).unsqueeze(1)
    )
    loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)

    model.train()
    for _ in range(epochs):
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()

    model.eval()
    with torch.no_grad():
        preds = model(torch.FloatTensor(X_test).to(device)).cpu().numpy().flatten()
    return preds


def walk_forward_backtest(
    prices: np.ndarray,
    sentiment: np.ndarray,
    model_configs: list,
    crypto: str,
    min_train_days: int = 200,
    step_size: int = 30,
    seq_len: int = SEQUENCE_LENGTH,
    epochs_per_fold: int = 50,
) -> dict:
    """
    Walk-forward (expanding window) evaluation.

    For each fold:
    - Train on days [0, train_end)
    - Test on days [train_end, train_end + step_size)
    - Expand training window and repeat

    Args:
        prices: Full price array
        sentiment: Full sentiment array
        model_configs: List of (name, model_type, units, use_sentiment)
        crypto: 'BTC' or 'ETH'
        min_train_days: Minimum training window size
        step_size: Number of days to test per fold
        seq_len: Sequence length for inputs
        epochs_per_fold: Training epochs per fold (reduced for speed)

    Returns:
        Dictionary with per-model walk-forward results
    """
    device = get_device()
    n = len(prices)
    results = {name: {"all_preds": [], "all_actual": [], "fold_metrics": []} for name, *_ in model_configs}

    # Also track baselines
    baseline_results = {
        "Naive": {"all_preds": [], "all_actual": [], "fold_metrics": []},
        "SMA-10": {"all_preds": [], "all_actual": [], "fold_metrics": []},
        "Drift": {"all_preds": [], "all_actual": [], "fold_metrics": []},
    }

    fold = 0
    train_end = min_train_days

    while train_end + step_size <= n:
        fold += 1
        test_end = min(train_end + step_size, n)
        train_prices = prices[:train_end]
        test_prices = prices[train_end:test_end]
        train_sent = sentiment[:train_end]
        test_sent = sentiment[train_end:test_end]

        print(f"\n  Fold {fold}: Train [0:{train_end}], Test [{train_end}:{test_end}]")

        # Need seq_len extra context for the first test prediction
        context_start = max(0, train_end - seq_len)
        context_prices = prices[context_start:test_end]
        context_sent = sentiment[context_start:test_end]

        # Baselines (use raw prices, no normalization needed)
        # Naive: predict today's price → actual is tomorrow
        if len(test_prices) > 0:
            naive_preds = prices[train_end - 1:test_end - 1]  # previous day
            baseline_results["Naive"]["all_preds"].extend(naive_preds.tolist())
            baseline_results["Naive"]["all_actual"].extend(test_prices.tolist())
            bl_metrics = compute_metrics(test_prices, naive_preds)
            baseline_results["Naive"]["fold_metrics"].append(bl_metrics)

            # SMA and Drift need at least `window` past days
            window = 10
            sma_preds_full = []
            drift_preds_full = []
            for j in range(len(test_prices)):
                day_idx = train_end + j
                history = prices[max(0, day_idx - window):day_idx]
                sma_preds_full.append(history.mean())
                if len(history) > 1:
                    drift_preds_full.append(history[-1] + np.mean(np.diff(history)))
                else:
                    drift_preds_full.append(history[-1])
            sma_preds_full = np.array(sma_preds_full)
            drift_preds_full = np.array(drift_preds_full)

            baseline_results["SMA-10"]["all_preds"].extend(sma_preds_full.tolist())
            baseline_results["SMA-10"]["all_actual"].extend(test_prices.tolist())
            baseline_results["SMA-10"]["fold_metrics"].append(compute_metrics(test_prices, sma_preds_full))

            baseline_results["Drift"]["all_preds"].extend(drift_preds_full.tolist())
            baseline_results["Drift"]["all_actual"].extend(test_prices.tolist())
            baseline_results["Drift"]["fold_metrics"].append(compute_metrics(test_prices, drift_preds_full))

        # Normalize using training data
        scaler = MinMaxScaler()
        train_norm = scaler.fit_transform(train_prices.reshape(-1, 1)).flatten()

        # Normalize test using same scaler
        all_prices_fold = prices[:test_end]
        all_norm = scaler.transform(all_prices_fold.reshape(-1, 1)).flatten()
        all_sent_fold = sentiment[:test_end]

        for name, mtype, units, use_sent in model_configs:
            input_size = 2 if use_sent else 1

            # Create training sequences
            if use_sent:
                X_train, y_train = create_sequences_with_current_sentiment(train_norm, train_sent, seq_len)
            else:
                X_train, y_train = create_sequences_no_sentiment(train_norm, seq_len)

            # Create test sequences from the full normalized array
            if use_sent:
                X_all, y_all = create_sequences_with_prev_sentiment(all_norm, all_sent_fold, seq_len)
            else:
                X_all, y_all = create_sequences_no_sentiment(all_norm, seq_len)

            # Extract only the test portion
            test_seq_start = train_end - seq_len  # index in sequence space
            X_test = X_all[test_seq_start:test_seq_start + len(test_prices)]
            y_test = y_all[test_seq_start:test_seq_start + len(test_prices)]

            if len(X_test) == 0:
                continue

            # Train and predict
            preds_norm = _train_and_predict_fold(
                mtype, units, input_size,
                X_train, y_train, X_test, device,
                epochs=epochs_per_fold, lr=LEARNING_RATE,
            )

            # Inverse transform
            preds = scaler.inverse_transform(preds_norm.reshape(-1, 1)).flatten()
            actual = scaler.inverse_transform(y_test.reshape(-1, 1)).flatten()

            fold_metrics = compute_metrics(actual, preds)
            results[name]["all_preds"].extend(preds.tolist())
            results[name]["all_actual"].extend(actual.tolist())
            results[name]["fold_metrics"].append(fold_metrics)
            print(f"    {name}: MAPE={fold_metrics['MAPE']:.3f}%, Acc={fold_metrics['Accuracy']:.2f}%")

        train_end += step_size

    # Aggregate results
    summary = {}

    # Baselines
    for bl_name, bl_data in baseline_results.items():
        if bl_data["all_actual"]:
            actual_arr = np.array(bl_data["all_actual"])
            preds_arr = np.array(bl_data["all_preds"])
            agg_metrics = compute_metrics(actual_arr, preds_arr)
            da = directional_accuracy(actual_arr, preds_arr)
            summary[bl_name] = {
                "aggregate_metrics": agg_metrics,
                "directional_accuracy": da,
                "num_folds": len(bl_data["fold_metrics"]),
                "is_baseline": True,
            }

    # Models
    for name, data in results.items():
        if data["all_actual"]:
            actual_arr = np.array(data["all_actual"])
            preds_arr = np.array(data["all_preds"])
            agg_metrics = compute_metrics(actual_arr, preds_arr)
            da = directional_accuracy(actual_arr, preds_arr)

            # Diebold-Mariano vs Naive baseline
            naive_arr = np.array(baseline_results["Naive"]["all_preds"])
            # Align lengths
            min_len = min(len(preds_arr), len(naive_arr), len(actual_arr))
            model_errors = actual_arr[:min_len] - preds_arr[:min_len]
            naive_errors = actual_arr[:min_len] - naive_arr[:min_len]
            dm_test = diebold_mariano_test(model_errors, naive_errors)

            summary[name] = {
                "aggregate_metrics": agg_metrics,
                "directional_accuracy": da,
                "dm_test_vs_naive": dm_test,
                "num_folds": len(data["fold_metrics"]),
                "per_fold_accuracy": [m["Accuracy"] for m in data["fold_metrics"]],
                "is_baseline": False,
            }

    return summary


# ═══════════════════════════════════════════════════════════════════════════
# 6. FULL BACKTEST RUNNER
# ═══════════════════════════════════════════════════════════════════════════

class PaperBacktest:
    """
    Full backtest to verify the paper's claims:

    Claim 1: FinBERT-enhanced models outperform plain LSTM/BiLSTM
    Claim 2: BiLSTM generally outperforms LSTM
    Claim 3: Models achieve high prediction accuracy
    Claim 4: Trading strategy is profitable vs buy-and-hold
    """

    def __init__(self, crypto: str):
        self.crypto = crypto
        self.device = get_device()
        print(f"\n{'='*70}")
        print(f"  BACKTEST: {crypto} — Verifying paper claims")
        print(f"  Device: {self.device}")
        print(f"{'='*70}")

        dataset_path = os.path.join(DATA_DIR, f"{crypto}_dataset.csv")
        if not os.path.exists(dataset_path):
            raise FileNotFoundError(
                f"{dataset_path} not found. Run data_collection.py first."
            )
        df = pd.read_csv(dataset_path, index_col=0, parse_dates=True)
        self.prices = df["Close"].values.astype(np.float32)
        self.sentiment = df["FinBERT_Score"].values.astype(np.float32)
        self.dates = df.index

        if crypto == "BTC":
            self.lstm_units = BTC_LSTM_UNITS
            self.buy_th = BTC_BUY_THRESHOLD
            self.sell_th = BTC_SELL_THRESHOLD
            self.tx_rate = BTC_TRANSACTION_RATE
        else:
            self.lstm_units = ETH_LSTM_UNITS
            self.buy_th = ETH_BUY_THRESHOLD
            self.sell_th = ETH_SELL_THRESHOLD
            self.tx_rate = ETH_TRANSACTION_RATE
        self.bilstm_units = BILSTM_UNITS

        self.model_configs = [
            ("LSTM", "lstm", self.lstm_units, False),
            ("FinBERT-LSTM", "lstm", self.lstm_units, True),
            ("Bi-LSTM", "bilstm", self.bilstm_units, False),
            ("FinBERT-Bi-LSTM", "bilstm", self.bilstm_units, True),
        ]

    def run_all(self, wf_step_size: int = 30, wf_epochs: int = 50) -> dict:
        """Run complete backtest suite."""
        report = {"crypto": self.crypto, "num_days": len(self.prices)}

        # ── Part A: Walk-forward evaluation ────────────────────────────────
        print("\n" + "-" * 70)
        print("  PART A: Walk-Forward Evaluation")
        print("-" * 70)
        wf_results = walk_forward_backtest(
            self.prices, self.sentiment,
            self.model_configs, self.crypto,
            min_train_days=200,
            step_size=wf_step_size,
            epochs_per_fold=wf_epochs,
        )
        report["walk_forward"] = wf_results

        # ── Part B: Single-split one-day-ahead + trading ──────────────────
        print("\n" + "-" * 70)
        print("  PART B: One-Day-Ahead Trading Backtest (single split)")
        print("-" * 70)
        report["trading"] = self._run_trading_backtest()

        # ── Part C: Claims verification ───────────────────────────────────
        print("\n" + "-" * 70)
        print("  PART C: Paper Claims Verification")
        print("-" * 70)
        report["claims"] = self._verify_claims(report)

        return report

    def _run_trading_backtest(self) -> dict:
        """Train one-day-ahead models and run realistic trading backtest."""
        n = len(self.prices)
        split = int(n * 0.85)
        train_prices = self.prices[:split]
        test_prices = self.prices[split:]
        train_sent = self.sentiment[:split]
        test_sent = self.sentiment[split:]

        # Validation split within training
        val_split = int(len(train_prices) * 0.85)
        subtrain_prices = train_prices[:val_split]
        val_prices_arr = train_prices[val_split:]
        subtrain_sent = train_sent[:val_split]
        val_sent = train_sent[val_split:]

        scaler = MinMaxScaler()
        subtrain_n = scaler.fit_transform(subtrain_prices.reshape(-1, 1)).flatten()
        val_n = scaler.transform(val_prices_arr.reshape(-1, 1)).flatten()
        test_n = scaler.transform(test_prices.reshape(-1, 1)).flatten()

        trading_results = {}
        seq_len = SEQUENCE_LENGTH

        for name, mtype, units, use_sent in self.model_configs:
            print(f"\n--- {name} ---")
            input_size = 2 if use_sent else 1

            if use_sent:
                X_sub, y_sub = create_sequences_with_current_sentiment(subtrain_n, subtrain_sent, seq_len)
                X_val, y_val = create_sequences_with_current_sentiment(val_n, val_sent, seq_len)
                X_test, y_test = create_sequences_with_prev_sentiment(test_n, test_sent, seq_len)
            else:
                X_sub, y_sub = create_sequences_no_sentiment(subtrain_n, seq_len)
                X_val, y_val = create_sequences_no_sentiment(val_n, seq_len)
                X_test, y_test = create_sequences_no_sentiment(test_n, seq_len)

            model = build_model(mtype, input_size, units).to(self.device)
            criterion = nn.MSELoss()
            optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

            train_ds = TensorDataset(torch.FloatTensor(X_sub), torch.FloatTensor(y_sub).unsqueeze(1))
            val_ds = TensorDataset(torch.FloatTensor(X_val), torch.FloatTensor(y_val).unsqueeze(1))
            train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
            val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)

            best_val_loss = float("inf")
            best_state = None
            for epoch in range(EPOCHS):
                model.train()
                for xb, yb in train_loader:
                    xb, yb = xb.to(self.device), yb.to(self.device)
                    optimizer.zero_grad()
                    loss = criterion(model(xb), yb)
                    loss.backward()
                    optimizer.step()

                model.eval()
                vl = 0
                with torch.no_grad():
                    for xb, yb in val_loader:
                        xb, yb = xb.to(self.device), yb.to(self.device)
                        vl += criterion(model(xb), yb).item() * xb.size(0)
                vl /= len(val_ds)
                if vl < best_val_loss:
                    best_val_loss = vl
                    best_state = copy.deepcopy(model.state_dict())

            model.load_state_dict(best_state)
            model.eval()
            with torch.no_grad():
                preds_norm = model(torch.FloatTensor(X_test).to(self.device)).cpu().numpy().flatten()

            preds = scaler.inverse_transform(preds_norm.reshape(-1, 1)).flatten()
            actual = scaler.inverse_transform(y_test.reshape(-1, 1)).flatten()

            # Prediction metrics
            metrics = compute_metrics(actual, preds)
            da = directional_accuracy(actual, preds)

            # Trading backtest with slippage
            trade_result = backtest_trading_strategy(
                actual, preds,
                self.buy_th, self.sell_th, self.tx_rate,
                slippage_bps=5.0,
            )

            trading_results[name] = {
                "prediction_metrics": metrics,
                "directional_accuracy": da,
                "trading": {
                    k: v for k, v in trade_result["strategy"].items()
                    if k not in ("equity_curve", "trades")
                },
                "buy_and_hold": trade_result["buy_and_hold"],
                "outperforms_buy_and_hold": trade_result["outperforms_bh"],
                "num_trades": trade_result["strategy"]["num_trades"],
            }

            strat = trade_result["strategy"]
            bh = trade_result["buy_and_hold"]
            print(f"  MAPE: {metrics['MAPE']:.3f}% | DA: {da['directional_accuracy_pct']:.1f}%")
            print(f"  Strategy: ${strat['profit']:+,.0f} (Sharpe: {strat['sharpe_ratio']:.2f}) | "
                  f"B&H: ${bh['profit']:+,.0f} (Sharpe: {bh['sharpe_ratio']:.2f}) | "
                  f"Beats B&H: {trade_result['outperforms_bh']}")

        return trading_results

    def _verify_claims(self, report: dict) -> dict:
        """
        Systematically verify each paper claim.
        """
        claims = {}
        wf = report.get("walk_forward", {})
        trading = report.get("trading", {})

        # ── Claim 1: FinBERT models outperform plain models ───────────────
        c1_pairs = [
            ("FinBERT-LSTM", "LSTM"),
            ("FinBERT-Bi-LSTM", "Bi-LSTM"),
        ]
        c1_results = []
        for finbert_name, plain_name in c1_pairs:
            fb = wf.get(finbert_name, {})
            pl = wf.get(plain_name, {})
            if fb and pl:
                fb_acc = fb.get("aggregate_metrics", {}).get("Accuracy", 0)
                pl_acc = pl.get("aggregate_metrics", {}).get("Accuracy", 0)
                fb_da = fb.get("directional_accuracy", {}).get("directional_accuracy_pct", 0)
                pl_da = pl.get("directional_accuracy", {}).get("directional_accuracy_pct", 0)
                c1_results.append({
                    "pair": f"{finbert_name} vs {plain_name}",
                    "finbert_accuracy": round(fb_acc, 2),
                    "plain_accuracy": round(pl_acc, 2),
                    "finbert_wins_accuracy": fb_acc > pl_acc,
                    "finbert_da": round(fb_da, 2),
                    "plain_da": round(pl_da, 2),
                    "finbert_wins_da": fb_da > pl_da,
                })

        finbert_wins = sum(1 for r in c1_results if r["finbert_wins_accuracy"]) + \
                       sum(1 for r in c1_results if r["finbert_wins_da"])
        total_comparisons = len(c1_results) * 2

        claims["claim_1_finbert_outperforms"] = {
            "paper_claim": "FinBERT-enhanced models outperform plain LSTM/BiLSTM",
            "results": c1_results,
            "verdict": "SUPPORTED" if finbert_wins > total_comparisons / 2 else "NOT SUPPORTED",
            "note": "Sentiment data is synthetic; real news sentiment needed for fair evaluation",
        }

        # ── Claim 2: BiLSTM outperforms LSTM ─────────────────────────────
        c2_pairs = [
            ("Bi-LSTM", "LSTM"),
            ("FinBERT-Bi-LSTM", "FinBERT-LSTM"),
        ]
        c2_results = []
        for bi_name, uni_name in c2_pairs:
            bi = wf.get(bi_name, {})
            uni = wf.get(uni_name, {})
            if bi and uni:
                bi_acc = bi.get("aggregate_metrics", {}).get("Accuracy", 0)
                uni_acc = uni.get("aggregate_metrics", {}).get("Accuracy", 0)
                bi_da = bi.get("directional_accuracy", {}).get("directional_accuracy_pct", 0)
                uni_da = uni.get("directional_accuracy", {}).get("directional_accuracy_pct", 0)
                c2_results.append({
                    "pair": f"{bi_name} vs {uni_name}",
                    "bilstm_accuracy": round(bi_acc, 2),
                    "lstm_accuracy": round(uni_acc, 2),
                    "bilstm_wins": bi_acc > uni_acc,
                    "bilstm_da": round(bi_da, 2),
                    "lstm_da": round(uni_da, 2),
                    "bilstm_wins_da": bi_da > uni_da,
                })

        bilstm_wins = sum(1 for r in c2_results if r["bilstm_wins"]) + \
                      sum(1 for r in c2_results if r["bilstm_wins_da"])

        claims["claim_2_bilstm_outperforms_lstm"] = {
            "paper_claim": "BiLSTM models generally outperform unidirectional LSTM",
            "results": c2_results,
            "verdict": "SUPPORTED" if bilstm_wins > len(c2_results) else "NOT SUPPORTED",
        }

        # ── Claim 3: Models outperform naive baselines ────────────────────
        naive_acc = wf.get("Naive", {}).get("aggregate_metrics", {}).get("Accuracy", 0)
        sma_acc = wf.get("SMA-10", {}).get("aggregate_metrics", {}).get("Accuracy", 0)
        model_accs = {}
        dm_tests = {}
        for name in ["LSTM", "FinBERT-LSTM", "Bi-LSTM", "FinBERT-Bi-LSTM"]:
            m = wf.get(name, {})
            if m:
                model_accs[name] = round(m.get("aggregate_metrics", {}).get("Accuracy", 0), 2)
                dm_tests[name] = m.get("dm_test_vs_naive", {})

        beats_naive = sum(1 for v in model_accs.values() if v > naive_acc)

        claims["claim_3_beats_baselines"] = {
            "paper_claim": "Deep learning models significantly outperform simple baselines",
            "baseline_naive_accuracy": round(naive_acc, 2),
            "baseline_sma_accuracy": round(sma_acc, 2),
            "model_accuracies": model_accs,
            "dm_tests_vs_naive": dm_tests,
            "models_beating_naive": f"{beats_naive}/{len(model_accs)}",
            "verdict": "SUPPORTED" if beats_naive == len(model_accs) else "PARTIALLY SUPPORTED" if beats_naive > 0 else "NOT SUPPORTED",
        }

        # ── Claim 4: Trading strategy is profitable ──────────────────────
        c4_results = []
        for name, data in trading.items():
            strat = data.get("trading", {})
            bh = data.get("buy_and_hold", {})
            c4_results.append({
                "model": name,
                "strategy_return": strat.get("total_return_pct", 0),
                "strategy_sharpe": strat.get("sharpe_ratio", 0),
                "strategy_max_dd": strat.get("max_drawdown_pct", 0),
                "bh_return": bh.get("total_return_pct", 0),
                "bh_sharpe": bh.get("sharpe_ratio", 0),
                "outperforms_bh": data.get("outperforms_buy_and_hold", False),
                "num_trades": data.get("num_trades", 0),
            })

        profitable = sum(1 for r in c4_results if r["strategy_return"] > 0)
        beats_bh = sum(1 for r in c4_results if r["outperforms_bh"])

        claims["claim_4_profitable_trading"] = {
            "paper_claim": "The model-based trading strategy generates profits",
            "results": c4_results,
            "profitable_models": f"{profitable}/{len(c4_results)}",
            "beats_buy_and_hold": f"{beats_bh}/{len(c4_results)}",
            "verdict": (
                "SUPPORTED" if profitable == len(c4_results) and beats_bh > 0
                else "PARTIALLY SUPPORTED" if profitable > 0
                else "NOT SUPPORTED"
            ),
        }

        # Print summary
        print(f"\n{'='*70}")
        print(f"  CLAIMS VERIFICATION SUMMARY — {self.crypto}")
        print(f"{'='*70}")
        for key, c in claims.items():
            print(f"\n  {c['paper_claim']}")
            print(f"    -> Verdict: {c['verdict']}")

        return claims


# ═══════════════════════════════════════════════════════════════════════════
# 7. REPORTING & VISUALIZATION
# ═══════════════════════════════════════════════════════════════════════════

def plot_walk_forward_results(wf_results: dict, crypto: str, filepath: str):
    """Bar chart comparing walk-forward accuracy across models and baselines."""
    names = []
    accuracies = []
    colors = []
    color_map = {
        "Naive": "#999999", "SMA-10": "#bbbbbb", "Drift": "#aaaaaa",
        "LSTM": "#ff9900", "FinBERT-LSTM": "#cc0000",
        "Bi-LSTM": "#0066cc", "FinBERT-Bi-LSTM": "#9900cc",
    }

    for name in ["Naive", "SMA-10", "Drift", "LSTM", "FinBERT-LSTM", "Bi-LSTM", "FinBERT-Bi-LSTM"]:
        data = wf_results.get(name)
        if data:
            names.append(name)
            accuracies.append(data["aggregate_metrics"]["Accuracy"])
            colors.append(color_map.get(name, "#333333"))

    fig, ax = plt.subplots(figsize=(12, 6))
    bars = ax.bar(names, accuracies, color=colors, edgecolor="black", linewidth=0.5)
    ax.set_ylabel("Accuracy (%)")
    ax.set_title(f"{crypto} Walk-Forward Accuracy: Models vs Baselines")
    ax.set_ylim(min(accuracies) - 2, max(accuracies) + 1)
    for bar, acc in zip(bars, accuracies):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.2,
                f"{acc:.1f}%", ha="center", fontsize=9)
    ax.axhline(y=accuracies[0], color="gray", linestyle="--", alpha=0.5, label="Naive baseline")
    ax.legend()
    plt.xticks(rotation=30, ha="right")
    fig.tight_layout()
    fig.savefig(filepath, dpi=150)
    plt.close(fig)


def plot_directional_accuracy(wf_results: dict, crypto: str, filepath: str):
    """Bar chart of directional accuracy (up/down prediction)."""
    names = []
    da_values = []
    colors = []
    color_map = {
        "Naive": "#999999", "SMA-10": "#bbbbbb", "Drift": "#aaaaaa",
        "LSTM": "#ff9900", "FinBERT-LSTM": "#cc0000",
        "Bi-LSTM": "#0066cc", "FinBERT-Bi-LSTM": "#9900cc",
    }

    for name in ["Naive", "SMA-10", "Drift", "LSTM", "FinBERT-LSTM", "Bi-LSTM", "FinBERT-Bi-LSTM"]:
        data = wf_results.get(name)
        if data and "directional_accuracy" in data:
            names.append(name)
            da_values.append(data["directional_accuracy"]["directional_accuracy_pct"])
            colors.append(color_map.get(name, "#333333"))

    fig, ax = plt.subplots(figsize=(12, 6))
    bars = ax.bar(names, da_values, color=colors, edgecolor="black", linewidth=0.5)
    ax.set_ylabel("Directional Accuracy (%)")
    ax.set_title(f"{crypto} Walk-Forward Directional Accuracy (Up/Down Prediction)")
    ax.axhline(y=50, color="red", linestyle="--", alpha=0.7, label="Random guess (50%)")
    for bar, da in zip(bars, da_values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.3,
                f"{da:.1f}%", ha="center", fontsize=9)
    ax.legend()
    plt.xticks(rotation=30, ha="right")
    fig.tight_layout()
    fig.savefig(filepath, dpi=150)
    plt.close(fig)


def plot_trading_comparison(trading_results: dict, crypto: str, filepath: str):
    """Compare strategy returns vs buy-and-hold for all models."""
    names = list(trading_results.keys())
    strat_returns = [trading_results[n]["trading"]["total_return_pct"] for n in names]
    bh_returns = [trading_results[n]["buy_and_hold"]["total_return_pct"] for n in names]

    x = np.arange(len(names))
    width = 0.35

    fig, ax = plt.subplots(figsize=(12, 6))
    b1 = ax.bar(x - width / 2, strat_returns, width, label="Model Strategy", color="#0066cc", edgecolor="black")
    b2 = ax.bar(x + width / 2, bh_returns, width, label="Buy & Hold", color="#ff9900", edgecolor="black")
    ax.set_ylabel("Return (%)")
    ax.set_title(f"{crypto} Trading Strategy vs Buy-and-Hold")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=30, ha="right")
    ax.legend()
    ax.axhline(y=0, color="black", linewidth=0.5)
    fig.tight_layout()
    fig.savefig(filepath, dpi=150)
    plt.close(fig)


def save_backtest_report(report: dict, crypto: str):
    """Save the full backtest report as JSON."""
    os.makedirs(RESULTS_DIR, exist_ok=True)
    filepath = os.path.join(RESULTS_DIR, f"{crypto}_backtest_report.json")

    # Make JSON-serializable (convert numpy types)
    def _serialize(obj):
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, (np.bool_,)):
            return bool(obj)
        raise TypeError(f"Object of type {type(obj)} is not JSON serializable")

    with open(filepath, "w") as f:
        json.dump(report, f, indent=2, default=_serialize)
    print(f"\nBacktest report saved to {filepath}")
    return filepath


# ═══════════════════════════════════════════════════════════════════════════
# 8. MAIN ENTRY POINT
# ═══════════════════════════════════════════════════════════════════════════

def run_backtest(crypto: str = "BTC", wf_step_size: int = 30, wf_epochs: int = 50):
    """
    Run full backtest for a cryptocurrency.

    Args:
        crypto: 'BTC' or 'ETH'
        wf_step_size: Walk-forward step size in days
        wf_epochs: Training epochs per walk-forward fold (lower = faster)
    """
    bt = PaperBacktest(crypto)
    report = bt.run_all(wf_step_size=wf_step_size, wf_epochs=wf_epochs)

    # Save report
    save_backtest_report(report, crypto)

    # Generate plots
    wf = report.get("walk_forward", {})
    if wf:
        plot_walk_forward_results(
            wf, crypto,
            os.path.join(RESULTS_DIR, f"{crypto}_backtest_wf_accuracy.png")
        )
        plot_directional_accuracy(
            wf, crypto,
            os.path.join(RESULTS_DIR, f"{crypto}_backtest_directional_accuracy.png")
        )

    trading = report.get("trading", {})
    if trading:
        plot_trading_comparison(
            trading, crypto,
            os.path.join(RESULTS_DIR, f"{crypto}_backtest_trading_comparison.png")
        )

    return report


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Backtest FinBERT-BiLSTM paper claims")
    parser.add_argument("--crypto", choices=["BTC", "ETH", "all"], default="BTC",
                        help="Cryptocurrency to backtest")
    parser.add_argument("--step", type=int, default=30,
                        help="Walk-forward step size in days (default: 30)")
    parser.add_argument("--epochs", type=int, default=50,
                        help="Epochs per walk-forward fold (default: 50)")
    args = parser.parse_args()

    cryptos = ["BTC", "ETH"] if args.crypto == "all" else [args.crypto]
    for c in cryptos:
        report = run_backtest(c, wf_step_size=args.step, wf_epochs=args.epochs)

        # Print final summary
        claims = report.get("claims", {})
        print(f"\n{'='*70}")
        print(f"  FINAL VERDICT -- {c}")
        print(f"{'='*70}")
        for key, claim in claims.items():
            print(f"  {claim['paper_claim']}")
            print(f"    -> {claim['verdict']}")
        print()

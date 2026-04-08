"""
Visualization utilities for plotting results.
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from config import RESULTS_DIR


def ensure_results_dir():
    os.makedirs(RESULTS_DIR, exist_ok=True)


def plot_training_loss(train_losses, val_losses, title, filepath):
    """Plot training and validation loss curves."""
    ensure_results_dir()
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(train_losses, label="Training Loss")
    ax.plot(val_losses, label="Validation Loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss (MSE)")
    ax.set_title(title)
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(filepath, dpi=150)
    plt.close(fig)


def plot_predictions(actual, predictions_dict, title, filepath):
    """
    Plot actual vs predicted prices for multiple models.

    Args:
        actual: Array of actual prices.
        predictions_dict: Dict of {model_name: predictions_array}.
        title: Plot title.
        filepath: Output file path.
    """
    ensure_results_dir()
    colors = {"LSTM": "orange", "FinBERT-LSTM": "red", "Bi-LSTM": "blue", "FinBERT-Bi-LSTM": "magenta"}

    fig, ax = plt.subplots(figsize=(14, 6))
    ax.plot(actual, color="black", linewidth=1.5, label="Actual Price")
    for name, preds in predictions_dict.items():
        ax.plot(preds, color=colors.get(name, "gray"), linewidth=1, alpha=0.8, label=name)
    ax.set_xlabel("Day")
    ax.set_ylabel("Price (USD)")
    ax.set_title(title)
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(filepath, dpi=150)
    plt.close(fig)


def plot_trading_signals(actual_prices, trades, title, filepath):
    """Plot prices with buy/sell signals."""
    ensure_results_dir()
    fig, ax = plt.subplots(figsize=(14, 6))
    ax.plot(actual_prices, color="black", linewidth=1, label="Actual Price")

    for trade in trades:
        day = trade["day"]
        if trade["action"] == "BUY":
            ax.scatter(day, actual_prices[day], color="green", marker="^", s=100, zorder=5)
        else:
            ax.scatter(day, actual_prices[day], color="red", marker="v", s=100, zorder=5)

    # Legend entries
    ax.scatter([], [], color="green", marker="^", s=100, label="Buy")
    ax.scatter([], [], color="red", marker="v", s=100, label="Sell")
    ax.set_xlabel("Day")
    ax.set_ylabel("Price (USD)")
    ax.set_title(title)
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(filepath, dpi=150)
    plt.close(fig)


def plot_future_predictions(actual, predicted, title, filepath):
    """Plot actual vs predicted future prices."""
    ensure_results_dir()
    days = np.arange(len(actual))
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(days, actual, color="blue", linewidth=1.5, label="Actual Price")
    ax.scatter(days, predicted, color="orange", s=40, zorder=5, label="Predicted Price")
    ax.set_xlabel("Day")
    ax.set_ylabel("Price (USD)")
    ax.set_title(title)
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(filepath, dpi=150)
    plt.close(fig)


def plot_metrics_comparison(results_dict, title, filepath):
    """Bar chart comparing metrics across models."""
    ensure_results_dir()
    models = list(results_dict.keys())
    mae_vals = [results_dict[m]["metrics"]["MAE"] for m in models]
    acc_vals = [results_dict[m]["metrics"]["Accuracy"] for m in models]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    bars1 = ax1.bar(models, mae_vals, color=["orange", "red", "blue", "magenta"])
    ax1.set_ylabel("MAE")
    ax1.set_title(f"{title} - MAE")
    ax1.tick_params(axis="x", rotation=15)
    for bar, val in zip(bars1, mae_vals):
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height(), f"{val:.2f}",
                 ha="center", va="bottom", fontsize=9)

    bars2 = ax2.bar(models, acc_vals, color=["orange", "red", "blue", "magenta"])
    ax2.set_ylabel("Accuracy (%)")
    ax2.set_title(f"{title} - Accuracy")
    ax2.tick_params(axis="x", rotation=15)
    for bar, val in zip(bars2, acc_vals):
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height(), f"{val:.2f}%",
                 ha="center", va="bottom", fontsize=9)

    fig.tight_layout()
    fig.savefig(filepath, dpi=150)
    plt.close(fig)

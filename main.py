"""
Main runner: FinBERT-BiLSTM Cryptocurrency Price Prediction.

Reproduces the experiments from:
"FinBERT-BiLSTM: A Deep Learning Model for Predicting Volatile
 Cryptocurrency Market Prices Using Market Sentiment Dynamics"
 (arXiv:2411.12748)

Usage:
    python main.py                    # Run all experiments
    python main.py --crypto BTC       # Run only BTC experiments
    python main.py --crypto ETH       # Run only ETH experiments
    python main.py --task intraday    # Run only intra-day prediction
    python main.py --task oneday      # Run only one-day-ahead + trading
    python main.py --task future_mdt  # Run only future MDT
    python main.py --task future_vet  # Run only future VET
"""

import argparse
import os
import json
import numpy as np

from config import DATA_DIR, RESULTS_DIR, MODEL_DIR
from data_collection import prepare_datasets
from training import Experiment
from trading_strategy import run_trading_simulation
from visualization import (
    plot_predictions, plot_training_loss, plot_metrics_comparison,
    plot_trading_signals, plot_future_predictions,
)


def save_results_summary(all_results: dict, filepath: str):
    """Save a JSON summary of all metrics."""

    def convert(obj):
        if isinstance(obj, (np.floating, np.float32, np.float64)):
            return float(obj)
        if isinstance(obj, (np.integer, np.int32, np.int64)):
            return int(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return obj

    summary = {}
    for key, val in all_results.items():
        if isinstance(val, dict) and "metrics" in val:
            summary[key] = {k: convert(v) for k, v in val["metrics"].items()}
        elif isinstance(val, dict):
            sub = {}
            for k2, v2 in val.items():
                if isinstance(v2, dict) and "metrics" in v2:
                    sub[k2] = {k: convert(v) for k, v in v2["metrics"].items()}
                elif isinstance(v2, dict) and "profit" in v2:
                    sub[k2] = {
                        "profit": convert(v2["profit"]),
                        "final_value": convert(v2["final_value"]),
                        "num_trades": convert(v2["num_trades"]),
                    }
            if sub:
                summary[key] = sub

    with open(filepath, "w") as f:
        json.dump(summary, f, indent=2, default=convert)
    print(f"\nResults summary saved to {filepath}")


def run_crypto_experiments(crypto: str, tasks: list[str]):
    """Run all requested experiments for one cryptocurrency."""
    dataset_path = os.path.join(DATA_DIR, f"{crypto}_dataset.csv")

    if not os.path.exists(dataset_path):
        print(f"Dataset not found at {dataset_path}. Preparing datasets...")
        prepare_datasets()

    exp = Experiment(crypto, dataset_path)
    all_results = {}

    # ─── Intra-Day ─────────────────────────────────────────────────────
    if "intraday" in tasks or "all" in tasks:
        intraday_results = exp.run_intraday()
        all_results["intraday"] = intraday_results

        # Plots
        for name, data in intraday_results.items():
            safe_name = name.replace("-", "_").replace(" ", "_")
            plot_training_loss(
                data["train_loss"], data["val_loss"],
                f"{crypto} {name} - Training/Validation Loss (Intra-Day)",
                os.path.join(RESULTS_DIR, f"{crypto}_intraday_loss_{safe_name}.png")
            )

        preds_dict = {n: d["predictions"] for n, d in intraday_results.items()}
        actual = list(intraday_results.values())[0]["actual"]
        plot_predictions(actual, preds_dict,
                         f"{crypto} - Intra-Day Price Predictions",
                         os.path.join(RESULTS_DIR, f"{crypto}_intraday_predictions.png"))
        plot_metrics_comparison(intraday_results,
                                f"{crypto} Intra-Day",
                                os.path.join(RESULTS_DIR, f"{crypto}_intraday_metrics.png"))

    # ─── One-Day-Ahead ─────────────────────────────────────────────────
    if "oneday" in tasks or "all" in tasks:
        oneday_results = exp.run_one_day_ahead()
        all_results["oneday"] = oneday_results

        preds_dict = {n: d["predictions"] for n, d in oneday_results.items()}
        actual = list(oneday_results.values())[0]["actual"]
        plot_predictions(actual, preds_dict,
                         f"{crypto} - One-Day-Ahead Price Predictions",
                         os.path.join(RESULTS_DIR, f"{crypto}_oneday_predictions.png"))
        plot_metrics_comparison(oneday_results,
                                f"{crypto} One-Day-Ahead",
                                os.path.join(RESULTS_DIR, f"{crypto}_oneday_metrics.png"))

        # Trading Strategy Simulation
        trading_results = run_trading_simulation(crypto, oneday_results)
        all_results["trading"] = trading_results

        for name, tdata in trading_results.items():
            if tdata["num_trades"] > 0:
                safe_name = name.replace("-", "_").replace(" ", "_")
                plot_trading_signals(
                    oneday_results[name]["actual"], tdata["trades"],
                    f"{crypto} {name} - Trading Signals",
                    os.path.join(RESULTS_DIR, f"{crypto}_trading_{safe_name}.png")
                )

    # ─── Future m-Day (MDT) ────────────────────────────────────────────
    if "future_mdt" in tasks or "all" in tasks:
        mdt_results = exp.run_future_mdt()
        all_results["future_mdt"] = mdt_results

        for name, data in mdt_results.items():
            safe_name = name.replace("-", "_").replace(" ", "_")
            plot_future_predictions(
                data["actual"], data["predictions"],
                f"{crypto} {name} - 30-Day Future Prediction (MDT)",
                os.path.join(RESULTS_DIR, f"{crypto}_future_mdt_{safe_name}.png")
            )
        plot_metrics_comparison(mdt_results,
                                f"{crypto} Future 30-Day (MDT)",
                                os.path.join(RESULTS_DIR, f"{crypto}_future_mdt_metrics.png"))

    # ─── Future m-Day (VET) ────────────────────────────────────────────
    if "future_vet" in tasks or "all" in tasks:
        vet_results = exp.run_future_vet()
        all_results["future_vet"] = vet_results

        for name, data in vet_results.items():
            safe_name = name.replace("-", "_").replace(" ", "_")
            plot_future_predictions(
                data["actual"], data["predictions"],
                f"{crypto} {name} - 30-Day Future Prediction (VET)",
                os.path.join(RESULTS_DIR, f"{crypto}_future_vet_{safe_name}.png")
            )
        plot_metrics_comparison(vet_results,
                                f"{crypto} Future 30-Day (VET)",
                                os.path.join(RESULTS_DIR, f"{crypto}_future_vet_metrics.png"))

    # Save summary
    save_results_summary(all_results, os.path.join(RESULTS_DIR, f"{crypto}_results.json"))

    return all_results


def print_final_summary(btc_results: dict, eth_results: dict):
    """Print a nicely formatted comparison table."""
    print("\n" + "=" * 80)
    print("  FINAL RESULTS SUMMARY")
    print("=" * 80)

    for task_name, task_label in [
        ("intraday", "Intra-Day"), ("oneday", "One-Day-Ahead"),
        ("future_mdt", "Future 30-Day (MDT)"), ("future_vet", "Future 30-Day (VET)")
    ]:
        print(f"\n  {task_label} Prediction:")
        print(f"  {'Model':<20s} | {'BTC MAE':>10s} {'BTC Acc':>10s} | {'ETH MAE':>10s} {'ETH Acc':>10s}")
        print(f"  {'-'*20}-+-{'-'*10}-{'-'*10}-+-{'-'*10}-{'-'*10}")

        btc_task = btc_results.get(task_name, {})
        eth_task = eth_results.get(task_name, {})

        for model_name in ["LSTM", "FinBERT-LSTM", "Bi-LSTM", "FinBERT-Bi-LSTM"]:
            btc_m = btc_task.get(model_name, {}).get("metrics", {})
            eth_m = eth_task.get(model_name, {}).get("metrics", {})
            btc_mae = f"{btc_m.get('MAE', 0):.2f}" if btc_m else "N/A"
            btc_acc = f"{btc_m.get('Accuracy', 0):.2f}%" if btc_m else "N/A"
            eth_mae = f"{eth_m.get('MAE', 0):.2f}" if eth_m else "N/A"
            eth_acc = f"{eth_m.get('Accuracy', 0):.2f}%" if eth_m else "N/A"
            print(f"  {model_name:<20s} | {btc_mae:>10s} {btc_acc:>10s} | {eth_mae:>10s} {eth_acc:>10s}")


def main():
    parser = argparse.ArgumentParser(description="FinBERT-BiLSTM Crypto Price Prediction")
    parser.add_argument("--crypto", choices=["BTC", "ETH", "all"], default="all",
                        help="Which cryptocurrency to run experiments for.")
    parser.add_argument("--task", choices=["intraday", "oneday", "future_mdt", "future_vet", "all"],
                        default="all", help="Which prediction task to run.")
    args = parser.parse_args()

    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(MODEL_DIR, exist_ok=True)
    os.makedirs(DATA_DIR, exist_ok=True)

    cryptos = ["BTC", "ETH"] if args.crypto == "all" else [args.crypto]
    tasks = [args.task] if args.task != "all" else ["all"]

    all_crypto_results = {}
    for crypto in cryptos:
        all_crypto_results[crypto] = run_crypto_experiments(crypto, tasks)

    if len(all_crypto_results) == 2:
        print_final_summary(all_crypto_results["BTC"], all_crypto_results["ETH"])

    print(f"\nAll plots and results saved to: {RESULTS_DIR}")
    print("Done!")


if __name__ == "__main__":
    main()

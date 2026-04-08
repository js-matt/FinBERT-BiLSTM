"""
Trading strategy simulation (Algorithm 3).

Simulates a simple buy/sell/hold strategy based on one-day-ahead predictions.
"""

import numpy as np
from config import (
    INITIAL_CAPITAL,
    BTC_BUY_THRESHOLD, BTC_SELL_THRESHOLD, BTC_TRANSACTION_RATE,
    ETH_BUY_THRESHOLD, ETH_SELL_THRESHOLD, ETH_TRANSACTION_RATE,
)


def simulate_trading(
    actual_prices: np.ndarray,
    predicted_prices: np.ndarray,
    buy_threshold: float,
    sell_threshold: float,
    transaction_rate: float,
    initial_capital: float = INITIAL_CAPITAL,
) -> dict:
    """
    Algorithm 3: Simulate trading based on one-day-ahead predictions.

    Args:
        actual_prices: Array of actual test prices.
        predicted_prices: Array of predicted prices (one-day-ahead).
        buy_threshold: Fractional price increase threshold to trigger buy.
        sell_threshold: Fractional price decrease threshold to trigger sell.
        transaction_rate: Transaction fee rate.
        initial_capital: Starting capital in USD.

    Returns:
        Dictionary with profit, final value, trades list, etc.
    """
    capital = initial_capital
    holdings = 0.0  # Amount of crypto held
    trades = []

    for i in range(1, len(actual_prices)):
        prev_price = actual_prices[i - 1]
        predicted_price = predicted_prices[i]

        price_change_ratio = (predicted_price - prev_price) / prev_price

        if price_change_ratio > buy_threshold and capital > 0:
            # Buy: invest all capital
            amount = capital / prev_price * (1 - transaction_rate)
            holdings += amount
            trades.append({"day": i, "action": "BUY", "price": prev_price, "amount": amount})
            capital = 0

        elif price_change_ratio < sell_threshold and holdings > 0:
            # Sell: liquidate all holdings
            proceeds = holdings * prev_price * (1 - transaction_rate)
            trades.append({"day": i, "action": "SELL", "price": prev_price, "amount": holdings})
            capital += proceeds
            holdings = 0

    # Final portfolio value
    final_value = capital + holdings * actual_prices[-1]
    profit = final_value - initial_capital

    return {
        "initial_capital": initial_capital,
        "final_value": final_value,
        "profit": profit,
        "num_trades": len(trades),
        "trades": trades,
    }


def run_trading_simulation(crypto: str, one_day_ahead_results: dict) -> dict:
    """
    Run trading simulation for all models using one-day-ahead predictions.

    Args:
        crypto: 'BTC' or 'ETH'
        one_day_ahead_results: Results dict from run_one_day_ahead()

    Returns:
        Dictionary of trading results per model.
    """
    if crypto == "BTC":
        buy_th, sell_th, tx_rate = BTC_BUY_THRESHOLD, BTC_SELL_THRESHOLD, BTC_TRANSACTION_RATE
    else:
        buy_th, sell_th, tx_rate = ETH_BUY_THRESHOLD, ETH_SELL_THRESHOLD, ETH_TRANSACTION_RATE

    print(f"\n{'='*60}")
    print(f"  [{crypto}] ONE-DAY-AHEAD TRADING STRATEGY")
    print(f"  Initial Capital: ${INITIAL_CAPITAL:,.2f}")
    print(f"  Buy threshold: {buy_th}, Sell threshold: {sell_th}")
    print(f"{'='*60}")

    trading_results = {}
    for name, data in one_day_ahead_results.items():
        result = simulate_trading(
            data["actual"], data["predictions"],
            buy_th, sell_th, tx_rate
        )
        trading_results[name] = result
        profit_str = f"${result['profit']:+,.2f}"
        print(f"  {name:20s} | Profit: {profit_str:>15s} | Trades: {result['num_trades']:>3d} | Final: ${result['final_value']:,.2f}")

    return trading_results

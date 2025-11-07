from __future__ import annotations

from pathlib import Path

from data.data_loader import load_price_data
from backtester.engine import BacktestEngine
from strategies.mean_reversion import MeanReversionStrategy
from strategies.momentum import MomentumStrategy
from risk.position_sizing import FixedFractionalPositionSizer
from risk.risk_manager import SimpleRiskManager


def run_example(strategy_name: str = "mean_reversion") -> None:
    """
    Run a sample backtest using either the mean-reversion or momentum strategy.

    This function:
      - Loads OHLCV data for a small universe of symbols.
      - Builds the event-driven backtest engine.
      - Executes the backtest with slippage and commissions.
      - Writes equity curve and trade logs to `logs/`.
      - Prints a concise performance summary.

    Risk assumptions (defaults):
      - Initial capital: 100,000 USD.
      - Fixed-fractional position sizing: 1% of equity risked per trade.
      - Stop-loss: 2% adverse move from entry.
      - Max portfolio drawdown: 20% (trading halted if breached).
    """
    root = Path(__file__).resolve().parent

    symbols = ["AAPL", "MSFT"]
    start = "2018-01-01"
    end = None

    print(f"Loading data for symbols: {symbols}")
    try:
        # Try local CSV first (data/AAPL.csv, data/MSFT.csv, ...)
        symbol_data = load_price_data(
            symbols=symbols,
            start=start,
            end=end,
            source="csv",
            data_dir=root / "data",
        )
        print("Loaded data from local CSV files in ./data.")
    except FileNotFoundError:
        print("CSV files not found in ./data. Falling back to Yahoo Finance (yfinance)...")
        symbol_data = load_price_data(
            symbols=symbols,
            start=start,
            end=end,
            source="yahoo",
            data_dir=root / "data",
        )
        print("Downloaded data from Yahoo Finance and cached to ./data.")

    if strategy_name.lower().startswith("mean"):
        strategy_cls = MeanReversionStrategy
    else:
        strategy_cls = MomentumStrategy

    print(f"Running backtest with strategy: {strategy_cls.__name__}")

    position_sizer = FixedFractionalPositionSizer(
        risk_per_trade=0.01,  # 1% of equity per trade
        stop_loss_pct=0.02,   # 2% stop-loss
    )
    risk_manager = SimpleRiskManager(
        max_drawdown_pct=0.20  # 20% maximum allowable drawdown
    )

    engine = BacktestEngine(
        symbol_data=symbol_data,
        strategy_cls=strategy_cls,
        initial_capital=100_000.0,
        position_sizer=position_sizer,
        risk_manager=risk_manager,
        log_dir=root / "logs",
    )

    results = engine.run_backtest()
    summary = results["summary"]

    print("\nBacktest Summary")
    print("----------------")
    print(f"Start Equity     : {summary['start_equity']:.2f}")
    print(f"End Equity       : {summary['end_equity']:.2f}")
    print(f"Total Return     : {summary['total_return_pct']:.2f}%")
    print(f"CAGR             : {summary['cagr_pct']:.2f}%")
    print(f"Annualized Vol   : {summary['annualized_vol_pct']:.2f}%")
    print(f"Sharpe Ratio     : {summary['sharpe']:.2f}")
    print(f"Max Drawdown     : {summary['max_drawdown_pct']:.2f}%")

    print("\nEquity curve and trades have been saved to the logs/ directory:")
    print("  - logs/equity_curve.csv")
    print("  - logs/trades.csv")
    print("\nTo explore the results interactively, run:")
    print("  streamlit run dashboard/app.py")

    print("\nDisclaimer: For educational and research use only — not financial advice or live trading.")


if __name__ == "__main__":
    # Change the argument to "momentum" to run the momentum strategy instead.
    run_example(strategy_name="mean_reversion")

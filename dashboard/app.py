from __future__ import annotations

from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st


def load_logs(logs_dir: Path) -> tuple[pd.DataFrame | None, pd.DataFrame | None]:
    """
    Load equity_curve and trades CSVs if they exist.

    Returns
    -------
    (equity_df, trades_df)
        Each is a DataFrame or None if the file is missing.
    """
    equity_path = logs_dir / "equity_curve.csv"
    trades_path = logs_dir / "trades.csv"

    equity_df = None
    trades_df = None

    if equity_path.exists():
        equity_df = pd.read_csv(equity_path, parse_dates=["datetime"])
    if trades_path.exists():
        trades_df = pd.read_csv(trades_path, parse_dates=["datetime"])

    return equity_df, trades_df


def main() -> None:
    """
    Launch an interactive Streamlit dashboard displaying:

      - Equity curve over time.
      - Drawdown chart.
      - Trade list with basic info.

    This dashboard only consumes offline logs produced by the backtester.
    It does not send any orders or connect to any brokerage API.
    """
    st.set_page_config(page_title="Research Trading Bot Dashboard", layout="wide")
    st.title("📊 Research Trading Bot — Backtest Dashboard")

    root = Path(__file__).resolve().parents[1]
    logs_dir = root / "logs"

    equity_df, trades_df = load_logs(logs_dir)

    if equity_df is None or equity_df.empty:
        st.warning("No equity_curve.csv found in logs/. Run main.py to generate backtest data.")
        return

    st.markdown("### Equity Curve")
    fig_eq = px.line(
        equity_df,
        x="datetime",
        y="equity",
        title="Equity Curve",
        labels={"datetime": "Date", "equity": "Portfolio Equity"},
    )
    st.plotly_chart(fig_eq, use_container_width=True)

    # Drawdown computation
    eq_series = equity_df.sort_values("datetime").set_index("datetime")["equity"].astype(float)
    running_max = eq_series.cummax()
    drawdown = eq_series / running_max - 1.0
    dd_df = drawdown.reset_index()
    dd_df.columns = ["datetime", "drawdown"]

    st.markdown("### Drawdown")
    fig_dd = px.area(
        dd_df,
        x="datetime",
        y="drawdown",
        title="Drawdown (fraction from peak)",
        labels={"datetime": "Date", "drawdown": "Drawdown"},
    )
    st.plotly_chart(fig_dd, use_container_width=True)

    if trades_df is not None and not trades_df.empty:
        st.markdown("### Trades")
        st.dataframe(trades_df.sort_values("datetime"), use_container_width=True)
    else:
        st.info("No trades were generated in this backtest.")

    st.caption("For educational and research use only — not financial advice or live trading.")


if __name__ == "__main__":
    main()

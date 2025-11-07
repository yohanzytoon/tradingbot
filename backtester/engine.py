from __future__ import annotations

import queue
from pathlib import Path
from typing import Any, Dict, List, Type

import numpy as np
import pandas as pd

from backtester.events import FillEvent, MarketEvent, OrderEvent, SignalEvent
from risk.position_sizing import FixedFractionalPositionSizer
from risk.risk_manager import SimpleRiskManager
from strategies.base import BaseStrategy


class HistoricDataHandler:
    """
    Historic data handler that feeds bars into the event queue.

    Assumes all symbol DataFrames share a (mostly) aligned date index.
    Internally, it steps forward one bar at a time and emits a MarketEvent
    that contains the latest bar for each symbol.
    """

    def __init__(self, events: queue.Queue, symbol_data: Dict[str, pd.DataFrame]) -> None:
        self.events = events
        self.symbol_data: Dict[str, pd.DataFrame] = {
            sym: df.sort_index().copy() for sym, df in symbol_data.items()
        }
        self.symbols: List[str] = list(self.symbol_data.keys())
        if not self.symbols:
            raise ValueError("HistoricDataHandler requires at least one symbol.")

        # Store bar history per symbol
        self.latest_symbol_data: Dict[str, List[pd.Series]] = {
            sym: [] for sym in self.symbols
        }

        # Use the minimum length to avoid index overrun
        self._data_length: int = min(len(df) for df in self.symbol_data.values())
        self._index: int = 0
        self.continue_backtest: bool = True

    def update_bars(self) -> None:
        """
        Move forward one bar and push a MarketEvent to the event queue.
        """
        if self._index >= self._data_length:
            self.continue_backtest = False
            return

        bars: Dict[str, pd.Series] = {}
        for sym in self.symbols:
            df = self.symbol_data[sym]
            bar = df.iloc[self._index]
            self.latest_symbol_data[sym].append(bar)
            bars[sym] = bar

        dt = next(iter(self.symbol_data.values())).index[self._index]
        self._index += 1

        self.events.put(MarketEvent(datetime=dt, bars=bars))

    def get_latest_bar(self, symbol: str) -> pd.Series:
        """
        Retrieve the latest bar for a given symbol.
        """
        return self.latest_symbol_data[symbol][-1]

    def get_latest_bars(self, symbol: str, N: int) -> List[pd.Series]:
        """
        Retrieve the latest N bars for a given symbol.
        """
        return self.latest_symbol_data[symbol][-N:]


class Portfolio:
    """
    Portfolio object responsible for:

      - Tracking positions and cash.
      - Applying fills to update holdings.
      - Computing portfolio equity from current prices.
      - Enforcing stop-loss and max-drawdown constraints (via RiskManager).

    It does NOT generate trading signals; those come from strategies.
    """

    def __init__(
        self,
        data_handler: HistoricDataHandler,
        events: queue.Queue,
        initial_capital: float,
        position_sizer: FixedFractionalPositionSizer,
        risk_manager: SimpleRiskManager,
    ) -> None:
        self.data_handler = data_handler
        self.events = events
        self.initial_capital = initial_capital
        self.position_sizer = position_sizer
        self.risk_manager = risk_manager

        self.cash: float = initial_capital
        self.positions: Dict[str, int] = {sym: 0 for sym in self.data_handler.symbols}
        self.stop_levels: Dict[str, float | None] = {sym: None for sym in self.data_handler.symbols}

        self.equity_curve: List[Dict[str, Any]] = []
        self.trades: List[Dict[str, Any]] = []

    def get_current_equity(self) -> float:
        """
        Compute current equity based on latest available prices.

        Returns
        -------
        float
            cash + marked-to-market positions.
        """
        total = self.cash
        for sym, qty in self.positions.items():
            if qty == 0:
                continue
            bars = self.data_handler.latest_symbol_data.get(sym)
            if not bars:
                continue
            price = float(bars[-1]["Close"])
            total += qty * price
        return total

    def update_market(self, event: MarketEvent) -> None:
        """
        Update portfolio value based on latest market data and risk state.

        This method:
          - Recomputes equity and updates the equity curve.
          - Updates the risk manager with current equity.
          - Triggers stop-loss exits if price breaches stop levels.
          - If max drawdown is reached, emits orders to flatten all positions.
        """
        # Update equity based on latest prices
        positions_value = 0.0
        for sym, qty in self.positions.items():
            if qty == 0:
                continue
            bar = event.bars[sym]
            price = float(bar["Close"])
            positions_value += qty * price

        equity = self.cash + positions_value
        self.risk_manager.update(equity)

        self.equity_curve.append(
            {
                "datetime": event.datetime,
                "equity": equity,
                "cash": self.cash,
                "positions_value": positions_value,
            }
        )

        # Stop-loss logic
        if not self.risk_manager.trading_halted:
            self._check_stop_losses(event)

        # Max drawdown flattening
        if self.risk_manager.trading_halted:
            self._flatten_all_positions(event)

    def _check_stop_losses(self, event: MarketEvent) -> None:
        """
        Emit orders to exit positions whose stop-loss levels have been breached.
        """
        for sym, qty in self.positions.items():
            if qty == 0:
                continue
            stop = self.stop_levels.get(sym)
            if stop is None:
                continue

            price = float(event.bars[sym]["Close"])
            dt = event.datetime

            if qty > 0 and price <= stop:
                # Long position stopped out
                self.events.put(
                    OrderEvent(
                        symbol=sym,
                        datetime=dt,
                        order_type="MKT",
                        quantity=abs(qty),
                        direction="SELL",
                        comment="STOP_LOSS",
                    )
                )
                self.stop_levels[sym] = None
            elif qty < 0 and price >= stop:
                # Short position stopped out
                self.events.put(
                    OrderEvent(
                        symbol=sym,
                        datetime=dt,
                        order_type="MKT",
                        quantity=abs(qty),
                        direction="BUY",
                        comment="STOP_LOSS",
                    )
                )
                self.stop_levels[sym] = None

    def _flatten_all_positions(self, event: MarketEvent) -> None:
        """
        Emit market orders to close all open positions immediately.
        """
        for sym, qty in list(self.positions.items()):
            if qty == 0:
                continue
            direction = "SELL" if qty > 0 else "BUY"
            self.events.put(
                OrderEvent(
                    symbol=sym,
                    datetime=event.datetime,
                    order_type="MKT",
                    quantity=abs(qty),
                    direction=direction,
                    comment="MAX_DRAWDOWN",
                )
            )
            # Stop levels will be cleared when fills are applied.

    def on_signal(self, event: SignalEvent) -> None:
        """
        Convert a strategy signal into an order, accounting for position sizing
        and current holdings.

        This function respects the risk manager: if trading is halted due to
        drawdown, signals are ignored.
        """
        if self.risk_manager.trading_halted:
            return

        symbol = event.symbol
        dt = event.datetime
        signal_type = event.signal_type.upper()

        # Latest price for sizing
        latest_bar = self.data_handler.get_latest_bar(symbol)
        price = float(latest_bar["Close"])

        current_qty = self.positions.get(symbol, 0)

        if signal_type == "EXIT":
            desired_qty = 0
            self.stop_levels[symbol] = None
        elif signal_type == "LONG":
            base_size = self.position_sizer.size_position(
                portfolio=self,
                symbol=symbol,
                price=price,
                direction="LONG",
            )
            desired_qty = base_size
            # Long stop-loss below entry
            self.stop_levels[symbol] = price * (1.0 - self.position_sizer.stop_loss_pct)
        elif signal_type == "SHORT":
            base_size = self.position_sizer.size_position(
                portfolio=self,
                symbol=symbol,
                price=price,
                direction="SHORT",
            )
            desired_qty = -base_size
            # Short stop-loss above entry
            self.stop_levels[symbol] = price * (1.0 + self.position_sizer.stop_loss_pct)
        else:
            return

        delta_qty = desired_qty - current_qty
        if delta_qty == 0:
            return

        direction = "BUY" if delta_qty > 0 else "SELL"

        self.events.put(
            OrderEvent(
                symbol=symbol,
                datetime=dt,
                order_type="MKT",
                quantity=abs(delta_qty),
                direction=direction,
                comment=f"FROM_SIGNAL_{signal_type}",
            )
        )

    def on_fill(self, event: FillEvent) -> None:
        """
        Apply a FillEvent to update positions and cash, and record the trade.
        """
        sym = event.symbol
        qty = event.quantity
        direction = event.direction.upper()
        price = event.fill_price
        commission = event.commission

        if direction == "BUY":
            self.positions[sym] = self.positions.get(sym, 0) + qty
            self.cash -= price * qty
        elif direction == "SELL":
            self.positions[sym] = self.positions.get(sym, 0) - qty
            self.cash += price * qty
        else:
            raise ValueError(f"Unknown fill direction: {direction}")

        self.cash -= commission

        self.trades.append(
            {
                "datetime": event.datetime,
                "symbol": sym,
                "direction": direction,
                "quantity": qty,
                "price": price,
                "commission": commission,
                "slippage": event.slippage,
            }
        )

    def get_equity_curve(self) -> pd.DataFrame:
        """Return the equity curve as a DataFrame."""
        if not self.equity_curve:
            return pd.DataFrame(columns=["datetime", "equity", "cash", "positions_value"])
        return pd.DataFrame(self.equity_curve)

    def get_trades(self) -> pd.DataFrame:
        """Return all recorded trades as a DataFrame."""
        if not self.trades:
            return pd.DataFrame(
                columns=[
                    "datetime",
                    "symbol",
                    "direction",
                    "quantity",
                    "price",
                    "commission",
                    "slippage",
                ]
            )
        return pd.DataFrame(self.trades)

    def get_performance_metrics(
        self,
        periods_per_year: int = 252,
        risk_free_rate: float = 0.0,
    ) -> Dict[str, float]:
        """
        Compute basic performance statistics from the equity curve.

        Metrics:
          - start_equity
          - end_equity
          - total_return_pct
          - cagr_pct (approximate)
          - annualized_vol_pct
          - sharpe
          - max_drawdown_pct
        """
        eq_df = self.get_equity_curve()
        if eq_df.empty:
            return {
                "start_equity": self.initial_capital,
                "end_equity": self.initial_capital,
                "total_return_pct": 0.0,
                "cagr_pct": 0.0,
                "annualized_vol_pct": 0.0,
                "sharpe": 0.0,
                "max_drawdown_pct": 0.0,
            }

        equity = eq_df["equity"].astype(float)
        start_equity = float(equity.iloc[0])
        end_equity = float(equity.iloc[-1])

        returns = equity.pct_change().dropna()
        if returns.empty:
            total_return_pct = (end_equity / start_equity - 1.0) * 100.0
            return {
                "start_equity": start_equity,
                "end_equity": end_equity,
                "total_return_pct": total_return_pct,
                "cagr_pct": total_return_pct,
                "annualized_vol_pct": 0.0,
                "sharpe": 0.0,
                "max_drawdown_pct": 0.0,
            }

        total_return = end_equity / start_equity - 1.0
        total_return_pct = total_return * 100.0

        n_periods = len(returns)
        avg_return = returns.mean()
        vol = returns.std(ddof=1)
        annualized_vol = vol * np.sqrt(periods_per_year)
        annualized_vol_pct = annualized_vol * 100.0

        # Simple approximation: RF rate is per year
        rf_per_period = risk_free_rate / periods_per_year
        if vol > 0:
            sharpe = (avg_return - rf_per_period) / vol * np.sqrt(periods_per_year)
        else:
            sharpe = 0.0

        # Approximate CAGR
        cagr = (1.0 + total_return) ** (periods_per_year / n_periods) - 1.0
        cagr_pct = cagr * 100.0

        running_max = equity.cummax()
        drawdown = equity / running_max - 1.0
        max_drawdown = drawdown.min()
        max_drawdown_pct = abs(float(max_drawdown) * 100.0)

        return {
            "start_equity": start_equity,
            "end_equity": end_equity,
            "total_return_pct": total_return_pct,
            "cagr_pct": cagr_pct,
            "annualized_vol_pct": annualized_vol_pct,
            "sharpe": float(sharpe),
            "max_drawdown_pct": max_drawdown_pct,
        }


class SimulatedBroker:
    """
    Simulated execution handler applying simple slippage and commission models.

    The broker converts OrderEvents into FillEvents using the latest available
    market price from the data handler, adjusted for slippage.
    """

    def __init__(
        self,
        events: queue.Queue,
        data_handler: HistoricDataHandler,
        slippage: float = 0.0005,          # 5 bps
        commission_per_share: float = 0.005,
        min_commission: float = 1.0,
    ) -> None:
        self.events = events
        self.data_handler = data_handler
        self.slippage = slippage
        self.commission_per_share = commission_per_share
        self.min_commission = min_commission

    def execute_order(self, event: OrderEvent) -> None:
        """
        Convert an OrderEvent into a FillEvent using a simple execution model.

        Slippage model:
          - BUY: price * (1 + slippage)
          - SELL: price * (1 - slippage)

        Commission model:
          - max(min_commission, commission_per_share * quantity)
        """
        symbol = event.symbol
        dt = event.datetime
        qty = event.quantity
        direction = event.direction.upper()

        latest_bar = self.data_handler.get_latest_bar(symbol)
        price = float(latest_bar["Close"])

        if direction == "BUY":
            fill_price = price * (1.0 + self.slippage)
        elif direction == "SELL":
            fill_price = price * (1.0 - self.slippage)
        else:
            raise ValueError(f"Unknown order direction: {direction}")

        commission = max(self.min_commission, self.commission_per_share * qty)

        self.events.put(
            FillEvent(
                symbol=symbol,
                datetime=dt,
                quantity=qty,
                direction=direction,
                fill_price=fill_price,
                commission=commission,
                slippage=self.slippage,
            )
        )


class BacktestEngine:
    """
    High-level orchestration of the event-driven backtest.

    Responsibilities:
      - Build and connect DataHandler, Strategy, Portfolio, and SimulatedBroker.
      - Run the main event loop until data is exhausted.
      - Persist results (equity curve and trades) to CSV logs.
      - Return in-memory DataFrames and a performance summary dict.
    """

    def __init__(
        self,
        symbol_data: Dict[str, pd.DataFrame],
        strategy_cls: Type[BaseStrategy],
        initial_capital: float,
        position_sizer: FixedFractionalPositionSizer,
        risk_manager: SimpleRiskManager,
        log_dir: Path | None = None,
    ) -> None:
        self.events: queue.Queue = queue.Queue()
        self.data_handler = HistoricDataHandler(self.events, symbol_data)
        self.position_sizer = position_sizer
        self.risk_manager = risk_manager
        self.portfolio = Portfolio(
            data_handler=self.data_handler,
            events=self.events,
            initial_capital=initial_capital,
            position_sizer=self.position_sizer,
            risk_manager=self.risk_manager,
        )
        self.strategy = strategy_cls(self.data_handler, self.events)
        self.broker = SimulatedBroker(self.events, self.data_handler)
        self.log_dir = log_dir or Path("logs")

    def run_backtest(self) -> Dict[str, Any]:
        """
        Execute the event-driven backtest until the data handler is exhausted.

        Returns
        -------
        dict
            {
              "equity_curve": pd.DataFrame,
              "trades": pd.DataFrame,
              "summary": dict[str, float],
            }
        """
        while self.data_handler.continue_backtest:
            self.data_handler.update_bars()

            while True:
                try:
                    event = self.events.get_nowait()
                except queue.Empty:
                    break

                if isinstance(event, MarketEvent):
                    self.portfolio.update_market(event)
                    self.strategy.on_bar(event)
                elif isinstance(event, SignalEvent):
                    self.portfolio.on_signal(event)
                elif isinstance(event, OrderEvent):
                    self.broker.execute_order(event)
                elif isinstance(event, FillEvent):
                    self.portfolio.on_fill(event)

        equity_df = self.portfolio.get_equity_curve()
        trades_df = self.portfolio.get_trades()
        summary = self.portfolio.get_performance_metrics()

        self._write_logs(equity_df, trades_df)

        return {
            "equity_curve": equity_df,
            "trades": trades_df,
            "summary": summary,
        }

    def _write_logs(self, equity_df: pd.DataFrame, trades_df: pd.DataFrame) -> None:
        """
        Persist equity curve and trades to CSV files in the log directory.
        """
        self.log_dir.mkdir(parents=True, exist_ok=True)

        equity_path = self.log_dir / "equity_curve.csv"
        trades_path = self.log_dir / "trades.csv"

        equity_df.to_csv(equity_path, index=False)
        trades_df.to_csv(trades_path, index=False)

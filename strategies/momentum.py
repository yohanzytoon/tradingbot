from __future__ import annotations

from typing import Dict

import pandas as pd

from backtester.events import MarketEvent, SignalEvent
from strategies.base import BaseStrategy


class MomentumStrategy(BaseStrategy):
    """
    Simple long-only momentum strategy using SMA crossovers.

    For each symbol:
      - Compute fast and slow SMAs of the close.
      - If fast SMA crosses above slow SMA and we're FLAT: LONG signal.
      - If fast SMA crosses below slow SMA and we're LONG: EXIT signal.

    This intentionally avoids leverage and shorting to keep risk assumptions
    simple and transparent.
    """

    def __init__(
        self,
        data_handler: object,
        events,
        fast_window: int = 20,
        slow_window: int = 50,
    ) -> None:
        super().__init__(data_handler, events)
        if fast_window >= slow_window:
            raise ValueError("fast_window should be < slow_window for a crossover strategy.")
        self.fast_window = fast_window
        self.slow_window = slow_window
        self.symbol_states: Dict[str, str] = {}  # 'FLAT' or 'LONG'

    def _get_state(self, symbol: str) -> str:
        return self.symbol_states.get(symbol, "FLAT")

    def _set_state(self, symbol: str, state: str) -> None:
        self.symbol_states[symbol] = state

    def on_bar(self, event: MarketEvent) -> None:
        for symbol in event.bars.keys():
            bars = self.data_handler.get_latest_bars(symbol, self.slow_window)
            if len(bars) < self.slow_window:
                continue

            closes = pd.Series([b["Close"] for b in bars], dtype=float)
            fast_sma = closes.iloc[-self.fast_window :].mean()
            slow_sma = closes.mean()
            dt = event.datetime

            state = self._get_state(symbol)

            if state == "FLAT" and fast_sma > slow_sma:
                self._set_state(symbol, "LONG")
                self.events.put(
                    SignalEvent(
                        symbol=symbol,
                        datetime=dt,
                        signal_type="LONG",
                        strength=1.0,
                    )
                )
            elif state == "LONG" and fast_sma < slow_sma:
                self._set_state(symbol, "FLAT")
                self.events.put(
                    SignalEvent(
                        symbol=symbol,
                        datetime=dt,
                        signal_type="EXIT",
                        strength=1.0,
                    )
                )

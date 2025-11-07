from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd

from backtester.events import MarketEvent, SignalEvent
from strategies.base import BaseStrategy


class MeanReversionStrategy(BaseStrategy):
    """
    Simple multi-asset mean-reversion strategy based on price z-scores.

    For each symbol:
      - Compute the z-score of the latest close price relative to its
        rolling SMA over `lookback` bars.
      - If z <= -z_entry and we're FLAT or SHORT: generate a LONG signal.
      - If z >= +z_entry and we're FLAT or LONG: generate a SHORT signal.
      - If in LONG and z >= -z_exit: generate EXIT signal.
      - If in SHORT and z <= +z_exit: generate EXIT signal.

    This is *not* production trading logic, but a clear and didactic example.
    """

    def __init__(
        self,
        data_handler: object,
        events,
        lookback: int = 20,
        z_entry: float = 1.0,
        z_exit: float = 0.5,
    ) -> None:
        super().__init__(data_handler, events)
        self.lookback = lookback
        self.z_entry = z_entry
        self.z_exit = z_exit
        # Track simple state per symbol: 'FLAT', 'LONG', or 'SHORT'
        self.symbol_states: Dict[str, str] = {}

    def _get_state(self, symbol: str) -> str:
        return self.symbol_states.get(symbol, "FLAT")

    def _set_state(self, symbol: str, state: str) -> None:
        self.symbol_states[symbol] = state

    def on_bar(self, event: MarketEvent) -> None:
        # For each symbol, compute z-score and generate signals.
        for symbol in event.bars.keys():
            bars = self.data_handler.get_latest_bars(symbol, self.lookback)
            if len(bars) < self.lookback:
                continue

            closes = pd.Series([b["Close"] for b in bars], dtype=float)
            mean = closes.mean()
            std = closes.std(ddof=1)
            if std == 0 or np.isnan(std):
                continue

            latest_close = closes.iloc[-1]
            z = (latest_close - mean) / std
            dt = event.datetime

            state = self._get_state(symbol)

            # Entry conditions
            if state in ("FLAT", "SHORT") and z <= -self.z_entry:
                self._set_state(symbol, "LONG")
                self.events.put(
                    SignalEvent(
                        symbol=symbol,
                        datetime=dt,
                        signal_type="LONG",
                        strength=1.0,
                    )
                )
            elif state in ("FLAT", "LONG") and z >= self.z_entry:
                self._set_state(symbol, "SHORT")
                self.events.put(
                    SignalEvent(
                        symbol=symbol,
                        datetime=dt,
                        signal_type="SHORT",
                        strength=1.0,
                    )
                )

            # Exit conditions
            elif state == "LONG" and z >= -self.z_exit:
                self._set_state(symbol, "FLAT")
                self.events.put(
                    SignalEvent(
                        symbol=symbol,
                        datetime=dt,
                        signal_type="EXIT",
                        strength=1.0,
                    )
                )
            elif state == "SHORT" and z <= self.z_exit:
                self._set_state(symbol, "FLAT")
                self.events.put(
                    SignalEvent(
                        symbol=symbol,
                        datetime=dt,
                        signal_type="EXIT",
                        strength=1.0,
                    )
                )

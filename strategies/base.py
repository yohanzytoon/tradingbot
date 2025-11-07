from __future__ import annotations

import queue
from abc import ABC, abstractmethod
from typing import Any

from backtester.events import MarketEvent


class BaseStrategy(ABC):
    """
    Abstract base class for all trading strategies.

    A strategy observes market events, computes indicators, and emits SignalEvents
    into the event queue. It does *not* manage positions or portfolio value
    directly; that is handled by the Portfolio and risk modules.
    """

    def __init__(self, data_handler: Any, events: queue.Queue) -> None:
        """
        Parameters
        ----------
        data_handler : object
            Data handler providing historical bar access
            (e.g., `get_latest_bars(symbol, N)`).
        events : queue.Queue
            Central event queue for the backtester.
        """
        self.data_handler = data_handler
        self.events = events

    @abstractmethod
    def on_bar(self, event: MarketEvent) -> None:
        """
        React to a new MarketEvent by potentially generating trading signals.

        Parameters
        ----------
        event : MarketEvent
            Latest market snapshot event.
        """
        raise NotImplementedError("on_bar must be implemented by subclasses.")

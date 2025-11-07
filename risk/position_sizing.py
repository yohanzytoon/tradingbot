from __future__ import annotations

from typing import Any


class FixedFractionalPositionSizer:
    """
    Fixed-fractional position sizing based on a per-trade risk budget.

    This position sizer assumes:
      - You risk a fixed fraction of current equity on each trade.
      - Risk per share is approximated by `price * stop_loss_pct`.

    For example, with:
      - risk_per_trade = 0.01 (1% of equity),
      - stop_loss_pct = 0.02 (2%),
      - equity = 100,000,
      - price = 100,

    The maximum dollar risk per trade is 1,000.
    Per-share risk is 100 * 0.02 = 2.
    Maximum shares = 1,000 / 2 = 500.
    """

    def __init__(self, risk_per_trade: float = 0.01, stop_loss_pct: float = 0.02) -> None:
        if not (0.0 < risk_per_trade < 1.0):
            raise ValueError("risk_per_trade must be in (0, 1).")
        if not (0.0 < stop_loss_pct < 1.0):
            raise ValueError("stop_loss_pct must be in (0, 1).")

        self.risk_per_trade = risk_per_trade
        self.stop_loss_pct = stop_loss_pct

    def size_position(
        self,
        portfolio: Any,
        symbol: str,
        price: float,
        direction: str,
    ) -> int:
        """
        Compute the desired absolute position size (number of shares).

        Parameters
        ----------
        portfolio : object
            Portfolio-like object exposing `get_current_equity()`.
        symbol : str
            Ticker symbol (unused in calculation but included for API symmetry).
        price : float
            Latest traded price.
        direction : str
            'LONG' or 'SHORT'. The direction does not change size,
            only how it is interpreted by the portfolio.

        Returns
        -------
        int
            Number of shares (non-negative integer). Zero means "no trade".
        """
        equity = float(portfolio.get_current_equity())
        if equity <= 0.0:
            return 0

        max_risk_dollars = equity * self.risk_per_trade
        per_share_risk = price * self.stop_loss_pct
        if per_share_risk <= 0:
            return 0

        shares = int(max_risk_dollars // per_share_risk)
        return max(shares, 0)

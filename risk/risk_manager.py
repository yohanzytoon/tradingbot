from __future__ import annotations


class SimpleRiskManager:
    """
    Simple portfolio-level risk manager based on maximum drawdown.

    This class tracks the running equity peak and current drawdown. Once the
    drawdown exceeds `max_drawdown_pct`, it sets `trading_halted = True`.

    When used with the Portfolio, trading can be automatically halted and
    positions flattened when this condition is reached.
    """

    def __init__(self, max_drawdown_pct: float = 0.2) -> None:
        """
        Parameters
        ----------
        max_drawdown_pct : float
            Maximum permissible drawdown as a fraction of peak equity.
            For example, 0.2 means a 20% drawdown limit.
        """
        if not (0.0 < max_drawdown_pct < 1.0):
            raise ValueError("max_drawdown_pct must be in (0, 1).")

        self.max_drawdown_pct = max_drawdown_pct
        self.equity_peak: float | None = None
        self.current_drawdown_pct: float = 0.0
        self.trading_halted: bool = False

    def reset(self) -> None:
        """Reset the internal state of the risk manager."""
        self.equity_peak = None
        self.current_drawdown_pct = 0.0
        self.trading_halted = False

    def update(self, current_equity: float) -> None:
        """
        Update drawdown state with the latest portfolio equity.

        Parameters
        ----------
        current_equity : float
            Latest total portfolio equity (cash + marked-to-market positions).
        """
        if current_equity <= 0.0:
            # Treat zero or negative equity as max drawdown reached.
            self.trading_halted = True
            self.current_drawdown_pct = self.max_drawdown_pct
            return

        if self.equity_peak is None:
            self.equity_peak = current_equity
            self.current_drawdown_pct = 0.0
            return

        if current_equity > self.equity_peak:
            self.equity_peak = current_equity
            self.current_drawdown_pct = 0.0
            return

        drawdown = (self.equity_peak - current_equity) / self.equity_peak
        self.current_drawdown_pct = drawdown

        if drawdown >= self.max_drawdown_pct:
            # Halt further trading; portfolio logic can flatten positions.
            self.trading_halted = True

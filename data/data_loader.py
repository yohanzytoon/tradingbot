from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd


def _filter_dates(
    df: pd.DataFrame,
    start: Optional[str] = None,
    end: Optional[str] = None,
) -> pd.DataFrame:
    """
    Restrict a DataFrame to a given [start, end] date range (inclusive).

    Parameters
    ----------
    df : pd.DataFrame
        OHLCV price data indexed by datetime.
    start : str, optional
        Start date in 'YYYY-MM-DD' format.
    end : str, optional
        End date in 'YYYY-MM-DD' format.

    Returns
    -------
    pd.DataFrame
        Filtered DataFrame.
    """
    if start is not None:
        df = df[df.index >= pd.to_datetime(start)]
    if end is not None:
        df = df[df.index <= pd.to_datetime(end)]
    return df


def load_price_data(
    symbols: List[str],
    start: Optional[str] = None,
    end: Optional[str] = None,
    source: str = "csv",
    data_dir: Path | str = "data",
) -> Dict[str, pd.DataFrame]:
    """
    Load OHLCV price data for a list of tickers.

    Parameters
    ----------
    symbols : list of str
        Ticker symbols (e.g., ['AAPL', 'MSFT']).
    start : str, optional
        Start date in 'YYYY-MM-DD' format.
    end : str, optional
        End date in 'YYYY-MM-DD' format.
    source : {'csv', 'yahoo'}
        - 'csv': load from data_dir / '{symbol}.csv'.
        - 'yahoo': download via yfinance and cache CSVs in data_dir.
    data_dir : str or Path
        Directory for CSV files.

    Returns
    -------
    dict[str, pd.DataFrame]
        Mapping from symbol to its OHLCV data.

    Notes
    -----
    - CSV format should follow standard Yahoo Finance columns:
      ['Date','Open','High','Low','Close','Adj Close','Volume'].
    - When using 'yahoo', no API key is required. This remains
      a pure research/data-fetching step, not connected to any broker.
    """
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)

    symbol_data: Dict[str, pd.DataFrame] = {}

    if source not in {"csv", "yahoo"}:
        raise ValueError("source must be 'csv' or 'yahoo'.")

    if source == "csv":
        for symbol in symbols:
            path = data_dir / f"{symbol}.csv"
            if not path.exists():
                raise FileNotFoundError(
                    f"CSV for {symbol} not found at {path}. "
                    f"Either create it or use source='yahoo'."
                )
            df = pd.read_csv(path, parse_dates=["Date"], index_col="Date")
            df = df.sort_index()
            df = _filter_dates(df, start, end)
            symbol_data[symbol] = df
        return symbol_data

    # source == "yahoo"
    try:
        import yfinance as yf  # type: ignore[import]
    except ImportError as exc:
        raise ImportError(
            "yfinance is required to use source='yahoo'. "
            "Install it with: pip install yfinance"
        ) from exc

    for symbol in symbols:
        df = yf.download(symbol, start=start, end=end)
        if df.empty:
            raise RuntimeError(f"No data returned from Yahoo Finance for symbol {symbol}.")
        # Standardize column names just in case
        df.index.name = "Date"
        df = df.sort_index()
        # Persist to CSV for reproducibility
        out_path = data_dir / f"{symbol}.csv"
        df.to_csv(out_path)
        symbol_data[symbol] = df

    return symbol_data

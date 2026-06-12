"""
mlfinlab/labeling/binary_labeling.py
=====================================
Binary forward-return labeling for financial ML.

Replaces triple-barrier labeling with a clean binary classification approach
appropriate for comparing information bars of different types.

Labeling scheme
---------------
For each event at time t (bar close):
  1. Exit time  t1 = first bar whose timestamp is >= t + num_days
  2. Log return  ret = log(close[t1] / close[t])
  3. Label       bin = +1 if ret >= 0, else -1

Why binary over triple-barrier
-------------------------------
Triple-barrier introduces three free parameters (pt, sl, vertical barrier)
that interact with bar frequency in non-obvious ways. Dollar bars and renko
bars have very different bar-per-day counts, so a 2× ATR profit target
means different things for each bar type. A fixed calendar-time holding
period gives an apples-to-apples comparison across all bar types, which is
the primary research objective of this paper.

The two-class formulation (+1/-1, no neutral class) removes the class
imbalance created by the "no-touch" outcome bin and simplifies the
model selection problem.

References
----------
de Prado, M. L. (2018). Advances in Financial Machine Learning, Ch.3.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def get_binary_labels(
    close     : pd.Series,
    t_events  : pd.DatetimeIndex,
    num_days  : float = 3.0,
    min_return: float = 0.0,
) -> tuple[pd.DataFrame, pd.Series]:
    """Compute binary forward-return labels for each event.

    Parameters
    ----------
    close : pd.Series
        Price series with a tz-aware DatetimeIndex (bar close prices).
    t_events : pd.DatetimeIndex
        Entry timestamps — should be a subset of close.index.
    num_days : float
        Calendar days to hold the position before measuring the outcome.
        Default 3 days matches the existing vertical barrier horizon.
    min_return : float
        Minimum absolute log-return required to keep an event (default 0.0
        keeps every event). Events below this threshold are dropped.
        Recommended range 0.001–0.005 if used.

    Returns
    -------
    labels : pd.DataFrame
        Index = t_events (after filtering).
        Columns:
            ret  float  log(close[t1] / close[t])
            bin  int    +1 (price rose or flat) or -1 (price fell)
    t1 : pd.Series
        Maps each event timestamp to its exit timestamp.
        Passed to WalkForwardCV / CPCV for purging and embargo.

    Notes
    -----
    Exit timestamp is the first bar at or after t + num_days, capped at
    the last available bar. Events whose entry or exit price is NaN or
    non-positive are silently dropped.

    Vectorised implementation: O(n_events * log(n_bars)).
    """
    holding_td = pd.Timedelta(days=num_days)
    bar_index  = close.index
    n_bars     = len(bar_index)

    if n_bars == 0 or len(t_events) == 0:
        empty_labels = pd.DataFrame(
            {"ret": pd.Series(dtype=float), "bin": pd.Series(dtype=int)}
        )
        empty_t1 = pd.Series(dtype=bar_index.dtype, name="t1")
        return empty_labels, empty_t1

    # Restrict t_events to timestamps present in the price series
    t_events = t_events.intersection(bar_index)
    if t_events.empty:
        empty_labels = pd.DataFrame(
            {"ret": pd.Series(dtype=float), "bin": pd.Series(dtype=int)}
        )
        empty_t1 = pd.Series(dtype=bar_index.dtype, name="t1")
        return empty_labels, empty_t1

    bar_arr_ns = bar_index.as_unit("ns").asi8       # int64 nanoseconds for searchsorted
    close_arr  = close.values.astype(np.float64)

    # Entry bar positions
    entry_pos = bar_index.searchsorted(t_events, side="left")
    entry_pos = np.minimum(entry_pos, n_bars - 1)

    # Exit bar positions: first bar >= t + num_days
    exit_ts_ns = (t_events + holding_td).as_unit("ns").asi8
    exit_pos   = np.searchsorted(bar_arr_ns, exit_ts_ns, side="left")
    exit_pos   = np.minimum(exit_pos, n_bars - 1)

    entry_prices = close_arr[entry_pos]
    exit_prices  = close_arr[exit_pos]
    exit_times   = bar_index[exit_pos]

    # Log returns — NaN when prices are zero or negative
    with np.errstate(divide="ignore", invalid="ignore"):
        rets = np.where(
            (entry_prices > 0) & (exit_prices > 0),
            np.log(exit_prices / entry_prices),
            np.nan,
        )

    bins = np.where(rets >= 0.0, 1, -1).astype(np.int8)

    # Filter: remove NaN returns and enforce min_return
    valid = ~np.isnan(rets)
    if min_return > 0.0:
        valid &= np.abs(rets) >= min_return

    t_arr      = np.asarray(t_events)[valid]
    rets_out   = rets[valid]
    bins_out   = bins[valid].astype(int)
    exit_arr   = np.asarray(exit_times)[valid]

    if len(t_arr) == 0:
        empty_labels = pd.DataFrame(
            {"ret": pd.Series(dtype=float), "bin": pd.Series(dtype=int)}
        )
        empty_t1 = pd.Series(dtype=bar_index.dtype, name="t1")
        return empty_labels, empty_t1

    idx    = pd.DatetimeIndex(t_arr, tz=bar_index.tz)
    labels = pd.DataFrame({"ret": rets_out, "bin": bins_out}, index=idx)
    t1     = pd.Series(
        pd.DatetimeIndex(exit_arr, tz=bar_index.tz),
        index=idx,
        name="t1",
    )
    return labels, t1

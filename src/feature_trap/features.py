"""Time-index and seasonal feature builders."""

from __future__ import annotations

import numpy as np
import pandas as pd


def trend_days(index: pd.DatetimeIndex, reference_start: pd.Timestamp) -> np.ndarray:
    return (index - reference_start).days.to_numpy(dtype=float).reshape(-1, 1)


def yearly_cycle(index: pd.DatetimeIndex) -> np.ndarray:
    """sin/cos of day-of-year. Meaningful for daily and monthly series."""
    doy = index.day_of_year.to_numpy(dtype=float)
    return np.column_stack(
        [np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25)]
    )


def month_cycle(index: pd.DatetimeIndex) -> np.ndarray:
    """sin/cos of calendar month.

    On *monthly* data this is annual seasonality (one sample per month), not a
    within-month cycle. On *daily* data it is a coarse annual cycle.
    """
    month = index.month.to_numpy(dtype=float)
    return np.column_stack(
        [np.sin(2 * np.pi * month / 12.0), np.cos(2 * np.pi * month / 12.0)]
    )


def weekly_cycle(index: pd.DatetimeIndex) -> np.ndarray:
    """sin/cos of day-of-week. Meaningful for daily series only."""
    dow = index.day_of_week.to_numpy(dtype=float)
    return np.column_stack(
        [np.sin(2 * np.pi * dow / 7.0), np.cos(2 * np.pi * dow / 7.0)]
    )


def build_features(
    index: pd.DatetimeIndex,
    reference_start: pd.Timestamp,
    *,
    yearly: bool = True,
    month: bool = True,
    weekly: bool = False,
) -> np.ndarray:
    parts = [trend_days(index, reference_start)]
    if yearly:
        parts.append(yearly_cycle(index))
    if month:
        parts.append(month_cycle(index))
    if weekly:
        parts.append(weekly_cycle(index))
    return np.hstack(parts)


def arange_features(n: int, start: int = 0) -> np.ndarray:
    """Integer index restarting at ``start``. Used to demo the broken timeline."""
    return np.arange(start, start + n, dtype=float).reshape(-1, 1)

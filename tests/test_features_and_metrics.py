"""Fast unit tests — no GP fitting."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from feature_trap.experiment import DATA, load_series, split_series
from feature_trap.features import build_features, trend_days


def test_data_files_exist() -> None:
    assert (DATA / "us_all_sectors_generation_monthly.csv").exists()
    assert (DATA / "morocco_daily_total_load.csv").exists()


def test_us_series_shape() -> None:
    series = load_series(DATA / "us_all_sectors_generation_monthly.csv")
    assert len(series) >= 290
    train, test = split_series(series)
    assert len(train) + len(test) == len(series)
    assert train.index.max() < test.index.min()


def test_broken_vs_aligned_origins_differ() -> None:
    idx = pd.date_range("2020-01-01", periods=12, freq="MS")
    train, test = idx[:8], idx[8:]
    broken_te = trend_days(test, test[0])
    aligned_te = trend_days(test, train[0])
    assert not np.allclose(broken_te, aligned_te)


def test_monthly_month_cycle_is_annual_period() -> None:
    """On monthly data, month sin/cos has period 12 samples = 1 year."""
    idx = pd.date_range("2020-01-01", periods=24, freq="MS")
    X = build_features(idx, idx[0], yearly=False, month=True)
    # January 2020 and January 2021 should match on the month cycle columns.
    assert np.allclose(X[0, 1:], X[12, 1:])

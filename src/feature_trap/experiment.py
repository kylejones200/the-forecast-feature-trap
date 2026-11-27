"""Ablation experiments for the feature-trap article.

US monthly GP numbers that match the published draft:
  broken trend (separate origins)  -> R² = -1.4652
  aligned seasonal (year + month)  -> R² = 0.6802
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from .features import arange_features, build_features, trend_days
from .gp import fit_gp, metrics, predict_gp

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA = REPO_ROOT / "data"


def load_series(path: Path) -> pd.Series:
    df = pd.read_csv(path, parse_dates=["date"]).sort_values("date")
    return df.set_index("date")["value"].astype(float)


def load_enriched(path: Path) -> tuple[pd.Series, pd.DataFrame]:
    df = pd.read_csv(path, parse_dates=["date"]).sort_values("date").reset_index(drop=True)
    exog_cols = [c for c in df.columns if c not in ("date", "value")]
    df = df.dropna(subset=["value", *exog_cols]).reset_index(drop=True)
    series = df.set_index("date")["value"].astype(float)
    exog = df.set_index("date")[exog_cols].astype(float)
    return series, exog


def split_series(series: pd.Series, test_size: float = 0.2) -> tuple[pd.Series, pd.Series]:
    n = len(series)
    cut = int(n * (1.0 - test_size))
    return series.iloc[:cut], series.iloc[cut:]


def _eval(
    name: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    *,
    n_restarts: int = 3,
) -> dict[str, object]:
    gpr, xs, ys = fit_gp(X_train, y_train, n_restarts=n_restarts)
    pred = predict_gp(gpr, xs, ys, X_test)
    row = {"scenario": name, **metrics(y_test, pred), "kernel": str(gpr.kernel_)}
    row["condition_number"] = float(np.linalg.cond(StandardScaler().fit_transform(X_train)))
    return row


def us_monthly_ablation(*, n_restarts: int = 3) -> pd.DataFrame:
    """One-change-at-a-time ablations on U.S. monthly generation."""
    series = load_series(DATA / "us_all_sectors_generation_monthly.csv")
    train, test = split_series(series)
    ref = train.index[0]
    rows: list[dict[str, object]] = []

    # Broken: train and test restart the time origin (article R² = -1.4652).
    rows.append(
        _eval(
            "broken_trend_separate_origins",
            trend_days(train.index, train.index[0]),
            train.to_numpy(),
            trend_days(test.index, test.index[0]),
            test.to_numpy(),
            n_restarts=n_restarts,
        )
    )
    # Timeline fix alone (still weak without seasonality).
    rows.append(
        _eval(
            "aligned_trend_only",
            trend_days(train.index, ref),
            train.to_numpy(),
            trend_days(test.index, ref),
            test.to_numpy(),
            n_restarts=n_restarts,
        )
    )
    # Yearly cycle (day-of-year sin/cos) on the aligned timeline.
    rows.append(
        _eval(
            "aligned_yearly",
            build_features(train.index, ref, yearly=True, month=False),
            train.to_numpy(),
            build_features(test.index, ref, yearly=True, month=False),
            test.to_numpy(),
            n_restarts=n_restarts,
        )
    )
    # Yearly + calendar-month cycle (article R² = 0.6802).
    # On monthly data, month sin/cos is annual seasonality, not a within-month cycle.
    rows.append(
        _eval(
            "aligned_yearly_plus_month",
            build_features(train.index, ref, yearly=True, month=True),
            train.to_numpy(),
            build_features(test.index, ref, yearly=True, month=True),
            test.to_numpy(),
            n_restarts=n_restarts,
        )
    )

    # Re-add exogenous weather/holiday features on the *corrected* timeline.
    series_e, exog = load_enriched(DATA / "us_all_sectors_generation_monthly_enriched.csv")
    train_e, test_e = split_series(series_e)
    ref_e = train_e.index[0]
    X_tr = np.hstack(
        [
            build_features(train_e.index, ref_e, yearly=True, month=True),
            exog.loc[train_e.index].to_numpy(),
        ]
    )
    X_te = np.hstack(
        [
            build_features(test_e.index, ref_e, yearly=True, month=True),
            exog.loc[test_e.index].to_numpy(),
        ]
    )
    rows.append(
        _eval(
            "aligned_seasonal_plus_exog",
            X_tr,
            train_e.to_numpy(),
            X_te,
            test_e.to_numpy(),
            n_restarts=n_restarts,
        )
    )
    return pd.DataFrame(rows)


def morocco_collinearity(*, n_restarts: int = 1) -> pd.DataFrame:
    """Daily Morocco load: seasonal GP vs exogenous features + condition numbers."""
    series, exog = load_enriched(DATA / "morocco_daily_total_load_enriched.csv")
    train, test = split_series(series)
    ref = train.index[0]
    rows: list[dict[str, object]] = []

    rows.append(
        _eval(
            "broken_arange",
            arange_features(len(train), 0),
            train.to_numpy(),
            arange_features(len(test), 0),
            test.to_numpy(),
            n_restarts=n_restarts,
        )
    )
    rows.append(
        _eval(
            "aligned_weekly_yearly",
            build_features(train.index, ref, yearly=True, month=False, weekly=True),
            train.to_numpy(),
            build_features(test.index, ref, yearly=True, month=False, weekly=True),
            test.to_numpy(),
            n_restarts=n_restarts,
        )
    )
    X_tr = np.hstack(
        [
            build_features(train.index, ref, yearly=True, month=False, weekly=True),
            exog.loc[train.index].to_numpy(),
        ]
    )
    X_te = np.hstack(
        [
            build_features(test.index, ref, yearly=True, month=False, weekly=True),
            exog.loc[test.index].to_numpy(),
        ]
    )
    rows.append(
        _eval(
            "aligned_seasonal_plus_exog",
            X_tr,
            train.to_numpy(),
            X_te,
            test.to_numpy(),
            n_restarts=n_restarts,
        )
    )
    return pd.DataFrame(rows)

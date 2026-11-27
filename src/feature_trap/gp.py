"""Gaussian Process fit/predict helpers matching the article setup."""

from __future__ import annotations

import numpy as np
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, Matern, WhiteKernel
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler


def fit_gp(
    X_train: np.ndarray,
    y_train: np.ndarray,
    *,
    n_restarts: int = 3,
    random_state: int = 42,
) -> tuple[GaussianProcessRegressor, StandardScaler, StandardScaler]:
    x_scaler = StandardScaler()
    y_scaler = StandardScaler()
    X_s = x_scaler.fit_transform(X_train)
    y_s = y_scaler.fit_transform(y_train.reshape(-1, 1)).ravel()

    kernel = (
        RBF(length_scale=1.0, length_scale_bounds=(1e-3, 1e1))
        + Matern(length_scale=1.0, nu=1.5, length_scale_bounds=(1e-3, 1e1))
        + WhiteKernel(noise_level=0.1, noise_level_bounds=(1e-5, 1e1))
    )
    gpr = GaussianProcessRegressor(
        kernel=kernel,
        alpha=0.0,
        n_restarts_optimizer=n_restarts,
        random_state=random_state,
    )
    gpr.fit(X_s, y_s)
    return gpr, x_scaler, y_scaler


def predict_gp(
    gpr: GaussianProcessRegressor,
    x_scaler: StandardScaler,
    y_scaler: StandardScaler,
    X: np.ndarray,
) -> np.ndarray:
    pred_s = gpr.predict(x_scaler.transform(X))
    return y_scaler.inverse_transform(pred_s.reshape(-1, 1)).ravel()


def metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "r2": float(r2_score(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mae": float(mean_absolute_error(y_true, y_pred)),
    }

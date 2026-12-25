from __future__ import annotations

import warnings

import numpy as np
from statsmodels.tsa.statespace.sarimax import SARIMAX


class SeasonalARIMAX24h:
    """Leak-free statsmodels SARIMAX(1,0,0)x(1,0,0,24) with exact 24-step recursive rollout."""

    def __init__(self, max_train_points: int = 2400, season_len: int = 24) -> None:
        self.max_train_points = max_train_points
        self.season_len = season_len
        self.mu_: float = 0.0
        self.phi1_: float = 0.0
        self.Phi_s_: float = 0.0
        self.fitted_: bool = False

    def fit(self, y_train_series: np.ndarray) -> "SeasonalARIMAX24h":
        y = np.asarray(y_train_series, dtype=float)
        y = y[np.isfinite(y)]
        if len(y) > self.max_train_points:
            y = y[-self.max_train_points :]

        self.mu_ = float(np.mean(y))
        z = y - self.mu_

        if np.std(z) < 1e-8 or len(z) < self.season_len * 3:
            self.phi1_ = 0.0
            self.Phi_s_ = 0.0
            self.fitted_ = True
            return self

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = SARIMAX(
                z,
                order=(1, 0, 0),
                seasonal_order=(1, 0, 0, self.season_len),
                trend="n",
                enforce_stationarity=True,
                enforce_invertibility=True,
            )
            res = model.fit(disp=False, maxiter=80)

        param_map = dict(zip(model.param_names, res.params))
        self.phi1_ = float(param_map.get("ar.L1", 0.0))
        self.Phi_s_ = float(param_map.get(f"ar.S.L{self.season_len}", 0.0))
        self.fitted_ = True
        return self

    def predict_from_history(self, full_series: np.ndarray, origin_indices: np.ndarray, horizon: int = 24) -> np.ndarray:
        """Vectorized exact h-step forecast from each origin index t using ONLY values <= t."""
        if not self.fitted_:
            raise RuntimeError("SeasonalARIMAX24h must be fitted before prediction.")

        y = np.asarray(full_series, dtype=float)
        idx = np.asarray(origin_indices, dtype=int)
        z = y - self.mu_
        s = self.season_len
        phi1 = self.phi1_
        Phi_s = self.Phi_s_

        # Start state at h=0 with observed z[t]
        valid_mask = idx >= s
        preds = np.full(len(idx), self.mu_, dtype=float)
        if not valid_mask.any():
            return preds

        v_idx = idx[valid_mask]
        z_hat_prev = z[v_idx].copy()

        # Exact SARIMAX(1,0,0)(1,0,0,s) recursion:
        # z_{t+h} = phi1 * z_{t+h-1} + Phi_s * z_{t+h-s} - phi1 * Phi_s * z_{t+h-s-1}
        # For h = 1..s, t+h-s <= t and t+h-s-1 <= t-1 (strictly observed past!)
        for h in range(1, horizon + 1):
            z_lag_s = z[v_idx + h - s]
            z_lag_s1 = z[v_idx + h - s - 1]
            z_hat_prev = phi1 * z_hat_prev + Phi_s * z_lag_s - (phi1 * Phi_s) * z_lag_s1

        preds[valid_mask] = self.mu_ + z_hat_prev
        return preds

    def predict_single_curve(self, recent_series: np.ndarray, horizon: int = 24) -> np.ndarray:
        """Predict 1..horizon curve from the trailing observations (length >= season_len + 1)."""
        y = np.asarray(recent_series, dtype=float)
        s = self.season_len
        if len(y) <= s:
            return np.full(horizon, float(y[-1]) if len(y) else self.mu_, dtype=float)

        z = y - self.mu_
        t = len(z) - 1
        out = np.zeros(horizon, dtype=float)
        z_prev = z[t]
        for h in range(1, horizon + 1):
            z_lag_s = z[t + h - s]
            z_lag_s1 = z[t + h - s - 1]
            z_prev = self.phi1_ * z_prev + self.Phi_s_ * z_lag_s - (self.phi1_ * self.Phi_s_) * z_lag_s1
            out[h - 1] = self.mu_ + z_prev
        return out
from __future__ import annotations

import json
import logging
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, LGBMRegressor, early_stopping, log_evaluation
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.multioutput import MultiOutputRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from agentweather.features.engineering import get_feature_columns, reconstruct_wind
from agentweather.features.hopsworks_store import HopsworksStore
from agentweather.models.explainability import explain_tabular_model
from agentweather.models.lstm_model import SequenceLSTMForecaster
from agentweather.models.metrics import (
    TARGET_SPECS,
    TargetSpec,
    circular_wind_direction_mae,
    clip_predictions,
    rain_probability_metrics,
    regression_metrics,
    rmse_skill_pct,
)
from agentweather.models.sarimax_model import SeasonalARIMAX24h

logger = logging.getLogger(__name__)

CURVE_METRICS = [
    "aqi",
    "temperature_c",
    "precipitation_mm",
    "humidity_pct",
    "uv_index",
    "wind_speed_kmh",
]

BACKTEST_METRICS = {
    "aqi",
    "temperature_c",
    "precipitation_mm",
    "rain_probability_pct",
    "humidity_pct",
    "uv_index",
    "wind_speed_kmh",
}


def split_time_series(
    df: pd.DataFrame,
    train_frac: float = 0.70,
    val_frac: float = 0.15,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Strict chronological Train / Validation / Test split returning row index positions."""
    n = len(df)
    if n < 60:
        raise ValueError(f"Need at least 60 rows for time-based split; got {n}.")
    train_end = int(n * train_frac)
    val_end = int(n * (train_frac + val_frac))
    return np.arange(0, train_end), np.arange(train_end, val_end), np.arange(val_end, n)


def _prepare_clean_matrix(
    df: pd.DataFrame, feature_cols: list[str], train_idx: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Fill any residual feature NaNs strictly using TRAINING medians (zero leakage)."""
    X_raw = df[feature_cols].astype(float).to_numpy()
    train_medians = np.nanmedian(X_raw[train_idx], axis=0)
    train_medians = np.where(np.isfinite(train_medians), train_medians, 0.0)

    X_clean = X_raw.copy()
    nan_rows, nan_cols = np.where(~np.isfinite(X_clean))
    X_clean[nan_rows, nan_cols] = train_medians[nan_cols]
    return X_clean, train_medians


def _evaluate_candidate(spec: TargetSpec, y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    clipped = clip_predictions(y_pred, spec.clip_min, spec.clip_max)
    if spec.task == "classification":
        return rain_probability_metrics(y_true, clipped)
    return regression_metrics(y_true, clipped)


def _fit_curve_models(
    df_train: pd.DataFrame,
    X_train_full: np.ndarray,
    horizon: int = 24,
) -> dict[str, Any]:
    """Train lightweight direct 1h..24h multi-output curves for the 6 core metrics."""
    curve_models: dict[str, Any] = {}
    n_train = len(df_train)
    if n_train < 120:
        return curve_models

    start = max(0, n_train - 6000)
    sub_df = df_train.iloc[start:].reset_index(drop=True)
    X_sub = X_train_full[start:]

    for col in CURVE_METRICS:
        if col not in sub_df.columns:
            continue
        Y_mat = np.column_stack(
            [sub_df[col].shift(-h).to_numpy(dtype=float) for h in range(1, horizon + 1)]
        )
        valid = np.all(np.isfinite(Y_mat), axis=1)
        if int(valid.sum()) < 80:
            continue
        base = LGBMRegressor(
            n_estimators=70,
            learning_rate=0.06,
            max_depth=5,
            num_leaves=23,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            verbose=-1,
            n_jobs=-1,
        )
        multi = MultiOutputRegressor(base, n_jobs=1)
        multi.fit(X_sub[valid], Y_mat[valid])
        curve_models[col] = multi
    return curve_models


def train_city_suite(
    city_df: pd.DataFrame,
    city_key: str,
    artifacts_dir: Path,
    explain_dir: Path,
    lstm_epochs: int = 18,
    skip_explain: bool = False,
) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]]]:
    """Run the 5-family tournament for one city across all targets, select champions, explain, and export 7d backtest."""
    df = city_df.sort_values("timestamp").reset_index(drop=True).copy()

    if "is_inference_only" in df.columns:
        df = df[~df["is_inference_only"].astype(bool)].reset_index(drop=True)

    feature_cols = get_feature_columns(df)
    train_pos, val_pos, test_pos = split_time_series(df, train_frac=0.70, val_frac=0.15)
    X_all, feature_medians = _prepare_clean_matrix(df, feature_cols, train_pos)

    city_report: dict[str, Any] = {
        "city": city_key,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "total_rows": len(df),
        "split_sizes": {"train": len(train_pos), "val": len(val_pos), "test": len(test_pos)},
        "split_ranges_utc": {
            "train": [str(df.loc[train_pos[0], "timestamp"]), str(df.loc[train_pos[-1], "timestamp"])],
            "val": [str(df.loc[val_pos[0], "timestamp"]), str(df.loc[val_pos[-1], "timestamp"])],
            "test": [str(df.loc[test_pos[0], "timestamp"]), str(df.loc[test_pos[-1], "timestamp"])],
        },
        "feature_count": len(feature_cols),
        "metrics": {},
    }

    champion_models: dict[str, Any] = {}
    explain_records: list[dict[str, Any]] = []
    backtest_metrics: dict[str, Any] = {}
    wind_test_preds: dict[str, np.ndarray] = {}
    wind_test_truth: dict[str, np.ndarray] = {}

    for spec in TARGET_SPECS:
        if spec.target_col not in df.columns or spec.current_col not in df.columns:
            continue

        y_all = df[spec.target_col].astype(float).to_numpy()
        cur_all = df[spec.current_col].astype(float).to_numpy()
        imp_mask = (
            df[spec.imputed_flag_col].astype(bool).to_numpy()
            if spec.imputed_flag_col in df.columns
            else np.zeros(len(df), dtype=bool)
        )

        # NEVER train or evaluate on imputed target values or missing targets
        valid_target = np.isfinite(y_all) & np.isfinite(cur_all) & (~imp_mask)
        tr_idx = train_pos[valid_target[train_pos]]
        va_idx = val_pos[valid_target[val_pos]]
        te_idx = test_pos[valid_target[test_pos]]

        if len(tr_idx) < 50 or len(va_idx) < 20 or len(te_idx) < 20:
            logger.warning("Skipping %s/%s due to insufficient clean targets.", city_key, spec.name)
            continue

        X_tr, y_tr = X_all[tr_idx], y_all[tr_idx]
        X_va, y_va = X_all[va_idx], y_all[va_idx]
        X_te, y_te = X_all[te_idx], y_all[te_idx]

        # 1. Naive 24h Persistence Baseline: y_hat(t+24) = y(t)
        base_scale = 100.0 if spec.task == "classification" else 1.0
        base_val_pred = cur_all[va_idx] * base_scale
        base_test_pred = cur_all[te_idx] * base_scale
        base_val_scores = _evaluate_candidate(spec, y_va, base_val_pred)
        base_test_scores = _evaluate_candidate(spec, y_te, base_test_pred)

        candidates: dict[str, dict[str, Any]] = {
            "persistence_24h": {
                "family": "baseline",
                "model": {"type": "persistence_24h", "source_col": spec.current_col, "scale": base_scale},
                "val": base_val_scores,
                "test": base_test_scores,
                "val_pred": base_val_pred,
                "test_pred": base_test_pred,
            }
        }

        # 2. Statistical Family: SARIMAX(1,0,0)(1,0,0,24)
        try:
            sarimax = SeasonalARIMAX24h(max_train_points=2400, season_len=24).fit(cur_all[train_pos])
            va_s = sarimax.predict_from_history(cur_all, va_idx, horizon=24) * base_scale
            te_s = sarimax.predict_from_history(cur_all, te_idx, horizon=24) * base_scale
            candidates["sarimax"] = {
                "family": "statistical",
                "model": sarimax,
                "val": _evaluate_candidate(spec, y_va, va_s),
                "test": _evaluate_candidate(spec, y_te, te_s),
                "val_pred": va_s,
                "test_pred": te_s,
            }
        except Exception as err:
            logger.warning("SARIMAX failed for %s/%s: %s", city_key, spec.name, err)

        # 3. Classical ML — Linear (RidgeCV or LogisticRegression)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if spec.task == "classification":
                linear_pipe = Pipeline(
                    [("scaler", StandardScaler()), ("model", LogisticRegression(max_iter=500, C=0.5))]
                )
                linear_pipe.fit(X_tr, y_tr.astype(int))
                va_lin = linear_pipe.predict_proba(X_va)[:, 1] * 100.0
                te_lin = linear_pipe.predict_proba(X_te)[:, 1] * 100.0
            else:
                linear_pipe = Pipeline(
                    [("scaler", StandardScaler()), ("model", RidgeCV(alphas=np.logspace(-1, 4, 12)))]
                )
                linear_pipe.fit(X_tr, y_tr)
                va_lin = linear_pipe.predict(X_va)
                te_lin = linear_pipe.predict(X_te)

        candidates["ridge"] = {
            "family": "classical_linear",
            "model": linear_pipe,
            "val": _evaluate_candidate(spec, y_va, va_lin),
            "test": _evaluate_candidate(spec, y_te, te_lin),
            "val_pred": va_lin,
            "test_pred": te_lin,
        }

        # 4. Classical ML — Random Forest
        if spec.task == "classification":
            rf = RandomForestClassifier(
                n_estimators=120, max_depth=10, min_samples_leaf=8, random_state=42, n_jobs=-1
            )
            rf.fit(X_tr, y_tr.astype(int))
            va_rf = rf.predict_proba(X_va)[:, 1] * 100.0
            te_rf = rf.predict_proba(X_te)[:, 1] * 100.0
        else:
            rf = RandomForestRegressor(
                n_estimators=120, max_depth=12, min_samples_leaf=6, random_state=42, n_jobs=-1
            )
            rf.fit(X_tr, y_tr)
            va_rf = rf.predict(X_va)
            te_rf = rf.predict(X_te)

        candidates["random_forest"] = {
            "family": "classical_tree",
            "model": rf,
            "val": _evaluate_candidate(spec, y_va, va_rf),
            "test": _evaluate_candidate(spec, y_te, te_rf),
            "val_pred": va_rf,
            "test_pred": te_rf,
        }

        # 5. Classical ML — LightGBM with validation early stopping
        lgb_callbacks = [
            early_stopping(stopping_rounds=35, verbose=False),
            log_evaluation(period=0),
        ]
        if spec.task == "classification":
            lgbm = LGBMClassifier(
                n_estimators=400,
                learning_rate=0.04,
                num_leaves=31,
                subsample=0.8,
                colsample_bytree=0.8,
                min_child_samples=25,
                random_state=42,
                verbose=-1,
                n_jobs=-1,
            )
            lgbm.fit(
                X_tr,
                y_tr.astype(int),
                eval_X=X_va,
                eval_y=y_va.astype(int),
                callbacks=lgb_callbacks,
            )
            va_lgb = lgbm.predict_proba(X_va)[:, 1] * 100.0
            te_lgb = lgbm.predict_proba(X_te)[:, 1] * 100.0
        else:
            lgbm = LGBMRegressor(
                n_estimators=400,
                learning_rate=0.04,
                num_leaves=31,
                subsample=0.8,
                colsample_bytree=0.8,
                min_child_samples=25,
                random_state=42,
                verbose=-1,
                n_jobs=-1,
            )
            lgbm.fit(
                X_tr,
                y_tr,
                eval_X=X_va,
                eval_y=y_va,
                callbacks=lgb_callbacks,
            )
            va_lgb = lgbm.predict(X_va)
            te_lgb = lgbm.predict(X_te)

        candidates["lightgbm"] = {
            "family": "classical_boosting",
            "model": lgbm,
            "val": _evaluate_candidate(spec, y_va, va_lgb),
            "test": _evaluate_candidate(spec, y_te, te_lgb),
            "val_pred": va_lgb,
            "test_pred": te_lgb,
        }

        # 6. Deep Learning — PyTorch 2-Layer Sequence LSTM
        try:
            lstm = SequenceLSTMForecaster(
                task=spec.task,
                seq_len=24,
                hidden_dim=48,
                epochs=lstm_epochs,
                batch_size=256,
                patience=4,
                seed=42,
            ).fit(X_all, tr_idx, y_tr, va_idx, y_va)
            va_lstm = lstm.predict_indices(X_all, va_idx)
            te_lstm = lstm.predict_indices(X_all, te_idx)
            candidates["pytorch_lstm"] = {
                "family": "deep_learning",
                "model": lstm,
                "val": _evaluate_candidate(spec, y_va, va_lstm),
                "test": _evaluate_candidate(spec, y_te, te_lstm),
                "val_pred": va_lstm,
                "test_pred": te_lstm,
            }
        except Exception as err:
            logger.warning("PyTorch LSTM failed for %s/%s: %s", city_key, spec.name, err)

        # Champion Selection: lowest validation RMSE
        best_name = min(candidates.keys(), key=lambda k: candidates[k]["val"]["rmse"])
        champion = candidates[best_name]
        val_skill = rmse_skill_pct(champion["val"]["rmse"], base_val_scores["rmse"])
        test_skill = rmse_skill_pct(champion["test"]["rmse"], base_test_scores["rmse"])

        champion_models[spec.name] = {
            "model_name": best_name,
            "family": champion["family"],
            "task": spec.task,
            "clip_min": spec.clip_min,
            "clip_max": spec.clip_max,
            "model": champion["model"],
            "val_metrics": champion["val"],
            "test_metrics": champion["test"],
        }

        if spec.name in {"wind_u", "wind_v"}:
            wind_test_preds[spec.name] = champion["test_pred"]
            wind_test_truth[spec.name] = y_te

        # Export trailing 7-day (168h) Held-Out Predicted vs. Actual vs. Baseline overlay
        if spec.name in BACKTEST_METRICS:
            n_bt = min(168, len(te_idx))
            bt_rows = te_idx[-n_bt:]
            bt_ts = [
                (pd.to_datetime(df.loc[int(i), "timestamp"], utc=True) + pd.Timedelta(hours=24)).isoformat()
                for i in bt_rows
            ]
            bt_actual = (y_te[-n_bt:] * 100.0) if spec.task == "classification" else y_te[-n_bt:]
            bt_pred = clip_predictions(champion["test_pred"][-n_bt:], spec.clip_min, spec.clip_max)
            bt_base = clip_predictions(base_test_pred[-n_bt:], spec.clip_min, spec.clip_max)

            backtest_metrics[spec.name] = {
                "unit": spec.unit,
                "champion_model": best_name,
                "test_mae": champion["test"]["mae"],
                "test_rmse": champion["test"]["rmse"],
                "baseline_mae": base_test_scores["mae"],
                "baseline_rmse": base_test_scores["rmse"],
                "skill_pct": test_skill,
                "target_timestamps_utc": bt_ts,
                "actual": [round(float(v), 2) for v in bt_actual],
                "predicted": [round(float(v), 2) for v in bt_pred],
                "baseline": [round(float(v), 2) for v in bt_base],
            }

        # Explainability (SHAP + LIME)
        if not skip_explain and spec.name in BACKTEST_METRICS:
            exp_name = best_name if best_name in {"lightgbm", "random_forest", "ridge"} else "lightgbm"
            exp_model = candidates[exp_name]["model"]
            exp_record = explain_tabular_model(
                model=exp_model,
                model_name=exp_name,
                task=spec.task,
                X_train=X_tr,
                X_eval=X_te,
                feature_names=feature_cols,
                city=city_key,
                metric=spec.name,
                out_dir=explain_dir,
            )
            explain_records.append(exp_record)

        city_report["metrics"][spec.name] = {
            "unit": spec.unit,
            "task": spec.task,
            "champion_model": best_name,
            "champion_family": champion["family"],
            "beats_baseline_val": best_name != "persistence_24h",
            "val_rmse_skill_pct": val_skill,
            "test_rmse_skill_pct": test_skill,
            "candidates": {
                k: {"family": v["family"], "val": v["val"], "test": v["test"]}
                for k, v in candidates.items()
            },
        }
        logger.info(
            "%s | %-20s | Champ=%-14s | Val RMSE=%.3f (base=%.3f, skill=%+.1f%%) | Test R2=%.3f",
            city_key,
            spec.name,
            best_name,
            champion["val"]["rmse"],
            base_val_scores["rmse"],
            val_skill,
            champion["test"]["r2"],
        )

    if "wind_u" in wind_test_preds and "wind_v" in wind_test_preds:
        n_min = min(len(wind_test_preds["wind_u"]), len(wind_test_preds["wind_v"]))
        _, pred_dir = reconstruct_wind(wind_test_preds["wind_u"][:n_min], wind_test_preds["wind_v"][:n_min])
        _, true_dir = reconstruct_wind(wind_test_truth["wind_u"][:n_min], wind_test_truth["wind_v"][:n_min])
        city_report["wind_direction_circular_mae_deg"] = circular_wind_direction_mae(true_dir, pred_dir)

    headline = [
        "aqi",
        "temperature_c",
        "precipitation_mm",
        "rain_probability_pct",
        "humidity_pct",
        "uv_index",
        "wind_speed_kmh",
    ]
    skills = [city_report["metrics"][m]["val_rmse_skill_pct"] for m in headline if m in city_report["metrics"]]
    city_report["mean_val_skill_pct"] = round(float(np.mean(skills)), 2) if skills else 0.0

    curve_models = _fit_curve_models(df.iloc[train_pos], X_all[train_pos], horizon=24)

    bundle = {
        "city": city_key,
        "trained_at_utc": city_report["trained_at_utc"],
        "feature_cols": feature_cols,
        "feature_medians": feature_medians,
        "champions": champion_models,
        "curve_models": curve_models,
        "summary": city_report,
    }

    city_art_dir = artifacts_dir / city_key
    city_art_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, city_art_dir / "champion_bundle.joblib", compress=3)
    with (city_art_dir / "metrics_report.json").open("w", encoding="utf-8") as f:
        json.dump(city_report, f, indent=2)
    with (city_art_dir / "backtest_7d.json").open("w", encoding="utf-8") as f:
        json.dump(
            {
                "city": city_key,
                "trained_at_utc": city_report["trained_at_utc"],
                "metrics": backtest_metrics,
            },
            f,
            indent=2,
        )

    return bundle, city_report, explain_records


def promote_bundle_to_hopsworks(
    store: HopsworksStore,
    city_key: str,
    city_art_dir: Path,
    city_report: dict[str, Any],
    force: bool = False,
) -> dict[str, Any]:
    """Champion vs. Challenger gate in Hopsworks Model Registry (replaces only if validation skill improves)."""
    model_name = f"agentweather_{city_key}_bundle"
    new_skill = float(city_report.get("mean_val_skill_pct", 0.0))

    prev_best_skill: float | None = None
    try:
        existing_models = store.mr.get_models(name=model_name)
        if existing_models:
            skills = [
                float(m.training_metrics.get("mean_val_skill_pct", -999.0))
                for m in existing_models
                if getattr(m, "training_metrics", None)
            ]
            if skills:
                prev_best_skill = max(skills)
    except Exception:
        prev_best_skill = None

    should_promote = force or prev_best_skill is None or new_skill > prev_best_skill
    decision = {
        "city": city_key,
        "model_name": model_name,
        "new_mean_val_skill_pct": new_skill,
        "previous_best_val_skill_pct": prev_best_skill,
        "promoted": should_promote,
    }

    if not should_promote:
        logger.info(
            "Challenger rejected for %s: new skill %.2f%% <= champion %.2f%%",
            city_key,
            new_skill,
            prev_best_skill,
        )
        return decision

    flat_metrics: dict[str, float] = {"mean_val_skill_pct": new_skill}
    for m_name, m_data in city_report["metrics"].items():
        champ_key = m_data["champion_model"]
        val_m = m_data["candidates"][champ_key]["val"]
        flat_metrics[f"{m_name}_val_rmse"] = float(val_m["rmse"])
        flat_metrics[f"{m_name}_val_r2"] = float(val_m["r2"])

    hw_model = store.mr.python.create_model(
        name=model_name,
        metrics=flat_metrics,
        description=(
            f"AgentWeather champion ensemble bundle for {city_key} "
            f"(mean validation skill over 24h persistence: {new_skill:+.2f}%)."
        ),
    )
    hw_model.save(str(city_art_dir), keep_original_files=True)
    logger.info("Promoted %s to Hopsworks Model Registry (skill=%+.2f%%).", model_name, new_skill)
    return decision
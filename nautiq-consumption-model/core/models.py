"""
models.py — The learned layer on top of the physics prior.

Three separate models, mirroring how the fuel is actually burned:

  1. ME residual model  — gradient boosting on ln(actual/prior). Median +
     quantile variants (P50/P75/P90) give honest prediction bands.
  2. AE model           — MT/day from vessel size/age/condition (mostly
     speed-independent hotel + machinery load).
  3. Boiler model       — MT/day, dominated by load condition & vessel size.

Validation is GROUPED BY VESSEL (GroupKFold on IMO): the model is scored on
vessels it has never seen — exactly the market-candidate situation. A random
row split would leak vessel identity and wildly overstate accuracy.

We use sklearn's HistGradientBoostingRegressor (LightGBM-class algorithm,
zero extra dependencies). Swap in LightGBM later if you want GPU/speed —
the interface is identical.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold

from .config import ML
from .features import feature_matrix


# ─────────────────────────────────────────────────────────────────────────────
# Container for everything the app needs at prediction time
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class TrainedModels:
    me_median: HistGradientBoostingRegressor
    me_quantiles: dict[float, HistGradientBoostingRegressor]
    ae_quantiles: dict[float, HistGradientBoostingRegressor]
    boiler_quantiles: dict[float, HistGradientBoostingRegressor]
    cv_report: pd.DataFrame          # per-fold metrics, grouped by vessel
    summary: dict = field(default_factory=dict)

    def save(self, path: str):
        joblib.dump(self, path)

    @staticmethod
    def load(path: str) -> "TrainedModels":
        return joblib.load(path)


def _hgb(loss: str = "squared_error", quantile: float | None = None):
    """Factory with shared hyperparameters from config.ML."""
    params = dict(ML["hgb_params"])
    if quantile is not None:
        return HistGradientBoostingRegressor(loss="quantile", quantile=quantile, **params)
    return HistGradientBoostingRegressor(loss=loss, **params)


# ─────────────────────────────────────────────────────────────────────────────
# Cross-validated evaluation (the honest number)
# ─────────────────────────────────────────────────────────────────────────────

def _grouped_cv_me(df: pd.DataFrame) -> pd.DataFrame:
    """
    GroupKFold CV of the ME model, grouped by IMO.
    Reports MAE/RMSE in MT/day for BOTH the raw physics prior and the
    physics+residual hybrid, so the value added by the ML layer is explicit.
    """
    X = feature_matrix(df, "me")
    y = df["target_residual"].to_numpy()
    prior = df["me_prior_mt_day"].to_numpy()
    actual = df["me_mt_day"].to_numpy()
    groups = df["imo"].to_numpy()

    n_folds = min(ML["cv_folds"], df["imo"].nunique())
    if n_folds < 2:
        return pd.DataFrame([{"fold": 0, "n_test": len(df),
                              "prior_mae": np.nan, "hybrid_mae": np.nan,
                              "prior_rmse": np.nan, "hybrid_rmse": np.nan,
                              "note": "only one vessel — CV not possible"}])

    rows = []
    for k, (tr, te) in enumerate(GroupKFold(n_splits=n_folds).split(X, y, groups)):
        m = _hgb().fit(X.iloc[tr], y[tr])
        pred_hybrid = prior[te] * np.exp(m.predict(X.iloc[te]))
        rows.append({
            "fold": k + 1,
            "n_test": len(te),
            "n_test_vessels": len(np.unique(groups[te])),
            "prior_mae":  float(np.mean(np.abs(prior[te] - actual[te]))),
            "hybrid_mae": float(np.mean(np.abs(pred_hybrid - actual[te]))),
            "prior_rmse":  float(np.sqrt(np.mean((prior[te] - actual[te]) ** 2))),
            "hybrid_rmse": float(np.sqrt(np.mean((pred_hybrid - actual[te]) ** 2))),
        })
    return pd.DataFrame(rows)


# ─────────────────────────────────────────────────────────────────────────────
# Training entry point
# ─────────────────────────────────────────────────────────────────────────────

def train_all(df: pd.DataFrame) -> TrainedModels:
    """
    Train ME residual (median + quantiles), AE and boiler quantile models on
    the full cleaned corpus, after computing the grouped-CV report.
    """
    cv = _grouped_cv_me(df)

    # ME residual — median (squared loss ≈ conditional mean of log-residual,
    # close to median here; quantile 0.5 model kept for strictness)
    X_me = feature_matrix(df, "me")
    y_me = df["target_residual"].to_numpy()
    me_median = _hgb().fit(X_me, y_me)
    me_q = {q: _hgb(quantile=q).fit(X_me, y_me) for q in ML["quantiles"]}

    # AE / boiler — direct MT/day quantile models
    X_ae = feature_matrix(df, "ae")
    ae_q = {q: _hgb(quantile=q).fit(X_ae, df["ae_mt_day"].to_numpy())
            for q in ML["quantiles"]}
    X_b = feature_matrix(df, "boiler")
    b_q = {q: _hgb(quantile=q).fit(X_b, df["boiler_mt_day"].to_numpy())
           for q in ML["quantiles"]}

    summary = {
        "n_rows": int(len(df)),
        "n_vessels": int(df["imo"].nunique()),
        "prior_mae": float(cv["prior_mae"].mean()) if "prior_mae" in cv else np.nan,
        "hybrid_mae": float(cv["hybrid_mae"].mean()) if "hybrid_mae" in cv else np.nan,
        "mean_me_mt_day": float(df["me_mt_day"].mean()),
    }
    return TrainedModels(me_median=me_median, me_quantiles=me_q,
                         ae_quantiles=ae_q, boiler_quantiles=b_q,
                         cv_report=cv, summary=summary)


# ─────────────────────────────────────────────────────────────────────────────
# Prediction-time helpers
# ─────────────────────────────────────────────────────────────────────────────

def predict_me_mt_day(models: TrainedModels, prior_mt_day: float,
                      X_row: pd.DataFrame,
                      perf_factor: float = 1.0) -> dict[float, float]:
    """
    ME consumption bands [MT/day]:

        cons_q = prior · exp(residual_q) · perf_factor

    perf_factor is the AIS-inferred vessel-specific multiplier (1.0 = fleet
    average condition for this vessel type/age).
    """
    out = {}
    for q, m in models.me_quantiles.items():
        out[q] = float(prior_mt_day * np.exp(m.predict(X_row)[0]) * perf_factor)
    return out


def predict_aux_mt_day(models: TrainedModels, X_ae: pd.DataFrame,
                       X_boiler: pd.DataFrame) -> tuple[dict, dict]:
    """AE and boiler bands [MT/day] (clipped at zero — no negative fuel)."""
    ae = {q: max(float(m.predict(X_ae)[0]), 0.0)
          for q, m in models.ae_quantiles.items()}
    boiler = {q: max(float(m.predict(X_boiler)[0]), 0.0)
              for q, m in models.boiler_quantiles.items()}
    return ae, boiler

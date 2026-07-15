"""
voyage.py — Weather-inclusive expected consumption for a market candidate.

This is the layer that answers your actual question:
    "average consumption at the median AIS speed"
as a WEATHER-INCLUSIVE voyage figure, not a calm-water benchmark.

Method (docs/CALCULATIONS.md §6):
  The route weather is a discrete distribution of (Hs, wind, weight) states —
  either a preset scenario from config.WEATHER_SCENARIOS or the candidate's
  own historical AIS weather exposure. For each state we run the full
  physics + residual + performance-factor pipeline at the requested speed,
  then take the probability-weighted average:

      E[cons] = Σ_i  w_i · cons(V, Hs_i, wind_i)

  Quantile bands (P50/P75/P90) are propagated per state and averaged the
  same way — i.e. they represent MODEL uncertainty at the expected weather,
  a chartering-friendly interpretation ("P90 = plan bunker at this figure").
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import ML, WEATHER_SCENARIOS
from .features import candidate_feature_row
from .models import TrainedModels, predict_aux_mt_day, predict_me_mt_day
from .physics import Vessel, me_consumption_mt_day


def scenario_from_ais(ais_obs: pd.DataFrame, n_bins: int = 5) -> list[tuple]:
    """
    Build a weather scenario from the candidate's own AIS history:
    bin observed (Hs, wind) into quantile bins → (Hs, wind, weight) states.
    This captures the trade the ship ACTUALLY sails.
    """
    obs = ais_obs.dropna(subset=["hs_m", "wind_speed_kn"])
    if len(obs) < n_bins * 2:
        return WEATHER_SCENARIOS["Moderate route (typical deep-sea mix)"]
    qs = np.linspace(0, 1, n_bins + 1)
    edges = obs["hs_m"].quantile(qs).to_numpy()
    states = []
    for i in range(n_bins):
        m = (obs["hs_m"] >= edges[i]) & (obs["hs_m"] <= edges[i + 1])
        if m.sum() == 0:
            continue
        states.append((float(obs.loc[m, "hs_m"].mean()),
                       float(obs.loc[m, "wind_speed_kn"].mean()),
                       float(m.mean())))
    total = sum(w for *_, w in states) or 1.0
    return [(h, w, wt / total) for h, w, wt in states]


def predict_voyage_consumption(models: TrainedModels, vessel: Vessel,
                               speed_kn: float, load_condition: str,
                               draft_m: float, age_years: float,
                               weather_states: list[tuple],
                               perf_factor: float = 1.0) -> dict:
    """
    Full prediction at one speed. Returns a dict with weather-averaged
    ME / AE / boiler / total bands and the per-state breakdown table.
    """
    me_bands = {q: 0.0 for q in ML["quantiles"]}
    ae_bands = {q: 0.0 for q in ML["quantiles"]}
    b_bands = {q: 0.0 for q in ML["quantiles"]}
    breakdown = []

    for hs, wind, w in weather_states:
        prior = me_consumption_mt_day(vessel, speed_kn, draft_m, hs, wind)
        X_me = candidate_feature_row(vessel, speed_kn, draft_m,
                                     load_condition, hs, wind, age_years)
        me_q = predict_me_mt_day(models, prior, X_me, perf_factor)

        X_aux = pd.DataFrame([{
            "dwt": vessel.dwt, "age_years": age_years,
            "load_is_laden": 1 if load_condition == "laden" else 0,
            "hs_m": hs,
        }])
        ae_q, b_q = predict_aux_mt_day(models,
                                       X_aux[ML["ae_features"]],
                                       X_aux[ML["boiler_features"]])
        for q in ML["quantiles"]:
            me_bands[q] += w * me_q[q]
            ae_bands[q] += w * ae_q[q]
            b_bands[q] += w * b_q[q]
        breakdown.append({"hs_m": hs, "wind_kn": wind, "weight": w,
                          "physics_prior_mt_day": prior,
                          "me_p50_mt_day": me_q[0.50]})

    total = {q: me_bands[q] + ae_bands[q] + b_bands[q] for q in ML["quantiles"]}
    return {"me": me_bands, "ae": ae_bands, "boiler": b_bands, "total": total,
            "breakdown": pd.DataFrame(breakdown)}


def speed_consumption_curve(models: TrainedModels, vessel: Vessel,
                            load_condition: str, draft_m: float,
                            age_years: float, weather_states: list[tuple],
                            perf_factor: float = 1.0,
                            speeds: np.ndarray | None = None) -> pd.DataFrame:
    """P50/P75/P90 TOTAL consumption across a speed range — the replacement
    for the scaled generic quadratic in the current CP tab."""
    if speeds is None:
        speeds = np.arange(8.0, 16.1, 0.5)
    rows = []
    for s in speeds:
        r = predict_voyage_consumption(models, vessel, float(s), load_condition,
                                       draft_m, age_years, weather_states,
                                       perf_factor)
        rows.append({"speed_kn": float(s),
                     "total_p50": r["total"][0.50],
                     "total_p75": r["total"][0.75],
                     "total_p90": r["total"][0.90],
                     "me_p50": r["me"][0.50]})
    return pd.DataFrame(rows)

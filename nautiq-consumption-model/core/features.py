"""
features.py — Builds the ML feature matrix from cleaned noon reports.

The residual model does not see raw columns only — it sees physically
meaningful combinations (Froude number, draft ratio, power utilisation,
direction factors). This keeps the learned correction interpretable and
helps it generalise across vessel sizes (a Handysize and a Newcastlemax at
the same Froude number behave more alike than at the same absolute speed).
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from .config import ML
from .physics import Vessel, me_consumption_mt_day, me_power_kw, vessel_from_row


G = 9.81


def _head_factor(series: pd.Series | None, index) -> pd.Series:
    """cos-like encoding of relative direction: 1=head, 0=beam, -1=following.
    Unknown direction → 0.4 (mixed-encounter average, mirrors physics.py)."""
    if series is None:
        return pd.Series(0.4, index=index)
    rad = np.deg2rad(pd.to_numeric(series, errors="coerce"))
    return pd.Series(np.cos(rad), index=index).fillna(0.4)


def build_feature_frame(cleaned: pd.DataFrame,
                        particulars: pd.DataFrame) -> pd.DataFrame:
    """
    Returns the cleaned frame + engineered feature columns + the physics
    prior prediction (me_prior_mt_day) + the residual target:

        target_residual = ln( me_mt_day_actual / me_prior_mt_day )

    A multiplicative log-residual keeps the correction dimensionless and
    well-behaved: exp(residual) is simply a consumption multiplier.
    """
    df = cleaned.copy()
    part_idx = particulars.set_index("imo")
    vessels: dict[int, Vessel] = {imo: vessel_from_row(row)
                                  for imo, row in part_idx.iterrows()}

    # ── Vessel-level features joined per row ────────────────────────────────
    df = df.join(part_idx[["dwt", "loa_m", "beam_m", "lbp_m",
                           "design_speed_kn", "me_mcr_kw"]], on="imo")
    df["lb_ratio"] = df["loa_m"] / df["beam_m"]
    df["load_is_laden"] = (df["load_condition"] == "laden").astype(int)

    # ── Hydrodynamic non-dimensionals ───────────────────────────────────────
    v_ms = df["speed_stw_kn"] * 0.5144
    df["froude"] = v_ms / np.sqrt(G * df["lbp_m"])

    # ── Direction encodings ─────────────────────────────────────────────────
    df["wave_head_factor"] = _head_factor(df.get("wave_dir_rel_deg"), df.index)
    df["wind_head_factor"] = _head_factor(df.get("wind_dir_rel_deg"), df.index)

    # ── Physics prior per row (the anchor the ML corrects) ──────────────────
    prior, util = [], []
    for _, r in df.iterrows():
        v = vessels[r["imo"]]
        wave_d = r.get("wave_dir_rel_deg")
        wind_d = r.get("wind_dir_rel_deg")
        prior.append(me_consumption_mt_day(
            v, r["speed_stw_kn"], r["draft_mean_m"], r["hs_m"],
            r["wind_speed_kn"], wave_d, wind_d))
        p_kw = me_power_kw(v, r["speed_stw_kn"], r["draft_mean_m"], r["hs_m"],
                           r["wind_speed_kn"], wave_d, wind_d)
        util.append(p_kw / v.me_mcr_kw)
    df["me_prior_mt_day"] = prior
    df["power_utilisation"] = util

    # ── Residual target (guard against zero/negative) ───────────────────────
    df = df[(df["me_prior_mt_day"] > 0.1) & (df["me_mt_day"] > 0.1)].copy()
    df["target_residual"] = np.log(df["me_mt_day"] / df["me_prior_mt_day"])

    return df


def feature_matrix(df: pd.DataFrame, which: str = "me") -> pd.DataFrame:
    """Slice the configured feature columns for the requested model."""
    cols = ML[f"{which}_features"]
    return df[cols].astype(float)


def candidate_feature_row(vessel: Vessel, speed_kn: float, draft_m: float,
                          load_condition: str, hs_m: float, wind_kn: float,
                          age_years: float) -> pd.DataFrame:
    """
    Build a single-row ME feature frame for a MARKET candidate at a given
    operating point (used at prediction time — must mirror build_feature_frame
    exactly, feature for feature).
    """
    v_ms = speed_kn * 0.5144
    p_kw = me_power_kw(vessel, speed_kn, draft_m, hs_m, wind_kn, None, None)
    row = {
        "speed_stw_kn": speed_kn,
        "froude": v_ms / math.sqrt(G * vessel.lbp_m),
        "draft_ratio": draft_m / vessel.draft_design_m,
        "load_is_laden": 1 if load_condition == "laden" else 0,
        "dwt": vessel.dwt,
        "loa_m": vessel.loa_m,
        "beam_m": vessel.beam_m,
        "lb_ratio": vessel.loa_m / vessel.beam_m,
        "age_years": age_years,
        "hs_m": hs_m,
        "wind_speed_kn": wind_kn,
        "wave_head_factor": 0.4,   # unknown direction → mixed-encounter average
        "wind_head_factor": 0.4,
        "power_utilisation": p_kw / vessel.me_mcr_kw,
    }
    return pd.DataFrame([row])[ML["me_features"]].astype(float)

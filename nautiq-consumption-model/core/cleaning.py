"""
cleaning.py — Quality control for the noon-report training corpus.

Philosophy: every dropped row is accounted for. The function returns both the
cleaned DataFrame and an AUDIT TRAIL (filter name → rows dropped) so you can
see exactly where data is lost and tune thresholds in config.QC.

Order matters: cheap structural checks first, physics-based checks last
(they need the particulars join).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import QC
from .physics import me_power_kw, vessel_from_row


def clean_noon_reports(noon: pd.DataFrame,
                       particulars: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Apply the full QC cascade.

    Returns
    -------
    cleaned : DataFrame  — rows that survived, with derived columns added:
        speed_stw_kn, me_mt_day, ae_mt_day, boiler_mt_day, draft_ratio,
        implied_sfoc_g_kwh, age_years
    audit   : DataFrame  — one row per filter: (step, dropped, remaining)
    """
    audit_rows = []
    df = noon.copy()

    def log(step: str, mask_keep: pd.Series):
        nonlocal df
        dropped = int((~mask_keep).sum())
        df = df[mask_keep]
        audit_rows.append({"step": step, "dropped": dropped, "remaining": len(df)})

    n0 = len(df)
    audit_rows.append({"step": "input rows", "dropped": 0, "remaining": n0})

    # ── 1. Structural completeness ──────────────────────────────────────────
    required_numeric = ["speed_obs_kn", "draft_mean_m", "distance_nm",
                        "steaming_hours", "me_cons_mt", "ae_cons_mt",
                        "boiler_cons_mt", "hs_m", "wind_speed_kn"]
    log("missing required values", df[required_numeric].notna().all(axis=1) & df["imo"].notna())

    # ── 2. Join particulars (rows without a matching IMO can't be modelled) ─
    part_idx = particulars.set_index("imo")
    log("IMO not in particulars", df["imo"].isin(part_idx.index))

    # ── 3. Steaming-leg definition ──────────────────────────────────────────
    log("steaming hours window",
        df["steaming_hours"].between(QC["min_steaming_hours"], QC["max_steaming_hours"]))
    log("speed window",
        df["speed_obs_kn"].between(QC["min_speed_kn"], QC["max_speed_kn"]))

    # ── 4. Speed–distance–time consistency ─────────────────────────────────
    implied_dist = df["speed_obs_kn"] * df["steaming_hours"]
    mismatch_pct = (df["distance_nm"] - implied_dist).abs() / implied_dist.clip(lower=1) * 100
    log("distance vs speed*time mismatch", mismatch_pct <= QC["max_dist_speed_mismatch_pct"])

    # ── 5. Derive per-day rates and STW ─────────────────────────────────────
    day_frac = df["steaming_hours"] / 24.0
    df = df.assign(
        me_mt_day=df["me_cons_mt"] / day_frac,
        ae_mt_day=df["ae_cons_mt"] / day_frac,
        boiler_mt_day=df["boiler_cons_mt"] / day_frac,
    )
    # STW: prefer reported; else SOG − favourable current; else SOG
    if "speed_stw_kn" in df.columns and df["speed_stw_kn"].notna().any():
        stw = df["speed_stw_kn"]
    else:
        stw = pd.Series(np.nan, index=df.index)
    if "current_kn" in df.columns:
        stw = stw.fillna(df["speed_obs_kn"] - df["current_kn"].fillna(0.0))
    stw = stw.fillna(df["speed_obs_kn"])
    df = df.assign(speed_stw_kn=stw)
    log("STW window", df["speed_stw_kn"].between(QC["min_speed_kn"] - 1.0,
                                                 QC["max_speed_kn"] + 1.0))

    # ── 6. Consumption sanity ───────────────────────────────────────────────
    log("ME consumption window",
        df["me_mt_day"].between(QC["min_me_cons_mt_day"], QC["max_me_cons_mt_day"]))
    log("AE consumption window",
        df["ae_mt_day"].between(0.0, QC["max_ae_cons_mt_day"]))
    log("boiler consumption window",
        df["boiler_mt_day"].between(0.0, QC["max_boiler_cons_mt_day"]))

    # ── 7. Weather plausibility ─────────────────────────────────────────────
    log("weather plausibility",
        (df["hs_m"].between(0, QC["max_hs_m"])) &
        (df["wind_speed_kn"].between(0, QC["max_wind_kn"])))

    # ── 8. Physics-based checks (need particulars) ──────────────────────────
    # Draft ratio + implied SFOC. Implied SFOC uses the physics power estimate
    # at the observed condition — a deliberately WIDE band that only rejects
    # reports that are physically impossible (e.g. 50 MT/day at 8 kn ballast).
    draft_ratio, implied_sfoc, ages = [], [], []
    vessels = {imo: vessel_from_row(row) for imo, row in part_idx.iterrows()}
    for _, r in df.iterrows():
        v = vessels[r["imo"]]
        draft_ratio.append(r["draft_mean_m"] / v.draft_design_m)
        p_kw = me_power_kw(v, r["speed_stw_kn"], r["draft_mean_m"],
                           r["hs_m"], r["wind_speed_kn"],
                           r.get("wave_dir_rel_deg"), r.get("wind_dir_rel_deg"))
        implied_sfoc.append(r["me_mt_day"] * 1.0e6 / 24.0 / max(p_kw, 1.0))
        ages.append(max(pd.Timestamp(r["report_date"]).year - v.built_year, 0)
                    if pd.notna(r["report_date"]) else 10)
    df = df.assign(draft_ratio=draft_ratio, implied_sfoc_g_kwh=implied_sfoc,
                   age_years=ages)

    log("draft ratio window",
        df["draft_ratio"].between(QC["min_draft_ratio"], QC["max_draft_ratio"]))
    log("implied SFOC window (physical possibility)",
        df["implied_sfoc_g_kwh"].between(QC["min_implied_sfoc"], QC["max_implied_sfoc"]))

    audit = pd.DataFrame(audit_rows)
    return df.reset_index(drop=True), audit

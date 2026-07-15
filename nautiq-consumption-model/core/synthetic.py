"""
synthetic.py — Generates a realistic DEMO fleet + noon reports so the app
runs end-to-end before you extract real data.

The generator deliberately builds in the effects the model must recover:
  * four bulker classes (Handysize → Newcastlemax) with plausible particulars
  * per-vessel "true" speed-power exponents and efficiency offsets
  * fouling that grows with vessel age (consumption multiplier)
  * weather response (waves + wind push consumption up)
  * AE ~ size-dependent hotel load; boiler higher in ballast (tank heating /
    cargo ops patterns approximated)
  * measurement noise + a small share of deliberately corrupted rows so the
    QC cascade has something to catch

If the trained model recovers these effects on held-out vessels, the pipeline
works. That is the point of the demo data — it is a test harness, not truth.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .physics import Vessel, me_consumption_mt_day

RNG = np.random.default_rng(7)

CLASSES = {
    #  name          dwt_rng          loa    beam  t_des  mcr_kw  v_des
    "Handysize":    ((28000, 40000),  180.0, 30.0, 10.2, 7200.0, 14.0),
    "Kamsarmax":    ((80000, 85000),  229.0, 32.3, 14.4, 9930.0, 14.2),
    "Capesize":     ((176000, 182000), 292.0, 45.0, 18.2, 16860.0, 14.5),
    "Newcastlemax": ((205000, 210000), 300.0, 50.0, 18.4, 17700.0, 14.5),
}


def make_fleet(n_vessels: int = 60) -> pd.DataFrame:
    """Vessel particulars table for a demo fleet across the four classes."""
    rows = []
    names = iter(range(1, n_vessels + 1))
    per_class = max(n_vessels // len(CLASSES), 1)
    imo = 9500000
    for cls, (dwt_rng, loa, beam, t_des, mcr, v_des) in CLASSES.items():
        for _ in range(per_class):
            imo += RNG.integers(3, 30)
            rows.append({
                "imo": imo,
                "vessel_name": f"DEMO {cls.upper()} {next(names):03d}",
                "vessel_type": "Bulk Carrier",
                "dwt": float(RNG.uniform(*dwt_rng)),
                "loa_m": loa * RNG.uniform(0.98, 1.02),
                "beam_m": beam,
                "draft_design_m": t_des * RNG.uniform(0.98, 1.02),
                "me_mcr_kw": mcr * RNG.uniform(0.93, 1.07),
                "design_speed_kn": v_des * RNG.uniform(0.97, 1.03),
                "built_year": int(RNG.integers(2005, 2023)),
                "sfoc_g_kwh": float(RNG.uniform(168, 182)),
            })
    return pd.DataFrame(rows)


def make_noon_reports(fleet: pd.DataFrame, reports_per_vessel: int = 120,
                      corrupt_share: float = 0.05) -> pd.DataFrame:
    """
    Simulated noon reports. "Truth" = physics prior × vessel bias × fouling ×
    lognormal noise, so the ML layer has real structure to learn.
    """
    rows = []
    for _, p in fleet.iterrows():
        v = Vessel(int(p.imo), p.dwt, p.loa_m, p.loa_m * 0.97, p.beam_m,
                   p.draft_design_m * 1.45, p.draft_design_m, p.me_mcr_kw,
                   p.design_speed_kn, p.sfoc_g_kwh, int(p.built_year))
        # Hidden per-vessel truth the model must recover
        vessel_bias = RNG.normal(1.0, 0.07)            # hull/engine individuality
        age = 2026 - int(p.built_year)
        fouling = 1.0 + 0.012 * age * RNG.uniform(0.5, 1.5)
        ae_base = 1.8 + p.dwt / 90000.0                # MT/day hotel load
        boiler_laden, boiler_ballast = 0.3, 1.1

        dates = pd.date_range("2023-01-05", periods=reports_per_vessel, freq="9D")
        for d in dates:
            laden = RNG.random() < 0.55
            draft = (v.draft_design_m * RNG.uniform(0.93, 1.0) if laden
                     else v.draft_design_m * RNG.uniform(0.45, 0.62))
            speed = RNG.uniform(10.0, 14.5)
            hs = float(np.clip(RNG.gamma(2.0, 0.8), 0, 8))
            wind = float(np.clip(hs * 6 + RNG.normal(4, 3), 0, 45))
            current = float(RNG.normal(0, 0.6))
            hours = 24.0

            me_true = me_consumption_mt_day(v, speed, draft, hs, wind)
            me = me_true * vessel_bias * fouling * RNG.lognormal(0, 0.05)
            ae = max(ae_base * RNG.lognormal(0, 0.10), 0.3)
            boiler = max((boiler_laden if laden else boiler_ballast)
                         * RNG.lognormal(0, 0.25), 0.0)

            sog = speed + current
            rows.append({
                "imo": int(p.imo),
                "report_date": d.date().isoformat(),
                "load_condition": "laden" if laden else "ballast",
                "speed_obs_kn": round(sog, 2),
                "current_kn": round(current, 2),
                "draft_mean_m": round(draft, 2),
                "distance_nm": round(sog * hours * RNG.uniform(0.98, 1.02), 1),
                "steaming_hours": hours,
                "me_cons_mt": round(me, 2),
                "ae_cons_mt": round(ae, 2),
                "boiler_cons_mt": round(boiler, 2),
                "hs_m": round(hs, 2),
                "wind_speed_kn": round(wind, 1),
                "wave_dir_rel_deg": round(float(RNG.uniform(0, 180)), 0),
                "wind_dir_rel_deg": round(float(RNG.uniform(0, 180)), 0),
            })

    df = pd.DataFrame(rows)

    # Corrupt a slice of rows so QC has real work to do
    n_bad = int(len(df) * corrupt_share)
    bad_idx = RNG.choice(df.index, n_bad, replace=False)
    third = max(n_bad // 3, 1)
    df.loc[bad_idx[:third], "me_cons_mt"] = RNG.uniform(90, 200, size=len(bad_idx[:third]))     # impossible ME
    df.loc[bad_idx[third:2 * third], "steaming_hours"] = RNG.uniform(2, 10, size=len(bad_idx[third:2 * third]))  # port days
    df.loc[bad_idx[2 * third:], "distance_nm"] = RNG.uniform(500, 800, size=len(bad_idx[2 * third:]))            # distance mismatch
    return df


def make_candidate_ais(vessel_row: pd.Series, n_obs: int = 200,
                       slow_factor: float = 0.94) -> pd.DataFrame:
    """AIS observation history for a demo market candidate that sails
    `slow_factor` slower than a fleet-average sister (fouled ship)."""
    v_des = float(vessel_row["design_speed_kn"])
    rows = []
    t0 = pd.Timestamp("2026-01-01")
    for i in range(n_obs):
        hs = float(np.clip(RNG.gamma(2.0, 0.7), 0, 6))
        wind = float(np.clip(hs * 6 + RNG.normal(3, 3), 0, 40))
        laden = RNG.random() < 0.5
        draft = (float(vessel_row["draft_design_m"]) * (0.96 if laden else 0.55))
        base = v_des * slow_factor - 0.35 * hs          # weather speed loss
        rows.append({
            "timestamp": (t0 + pd.Timedelta(hours=6 * i)).isoformat(),
            "speed_sog_kn": round(max(base + RNG.normal(0, 0.4), 5.0), 2),
            "draft_m": round(draft, 2),
            "hs_m": round(hs, 2),
            "wind_speed_kn": round(wind, 1),
            "current_kn": round(float(RNG.normal(0, 0.5)), 2),
        })
    return pd.DataFrame(rows)

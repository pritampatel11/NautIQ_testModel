"""
performance_factor.py — Individualising a MARKET vessel from its AIS track.

The problem: for a pre-fixture candidate we know speed-under-weather from
AIS but never fuel. The one thing AIS does reveal is whether the ship is
FAST or SLOW for her type: compare each observed good-weather speed with the
speed the physics prior says a fleet-average sister would achieve at service
power in the same draft/weather.

Method (docs/CALCULATIONS.md §5):
  1. Filter observations to the good-weather window (config.GOOD_WEATHER) —
     same filter philosophy as the NautIQ AIS tab.
  2. For each observation, solve P_physics(V_exp, draft, weather) = CSR for
     V_exp (bisection — the power curve is monotonic in V).
  3. Speed ratio r = median(V_obs / V_exp).
  4. Convert the speed deficit to a consumption multiplier AT FIXED SPEED
     via the speed-power exponent:  perf_factor = (1/r)^n.
  5. Clip to config bounds so a noisy track cannot produce a wild factor.

Honest caveat (stated in the app): AIS never shows engine power, so this
assumes the vessel steams near CSR in good weather — normal for laden deep-sea
passages, less true for eco-steaming legs. The median over many observations
plus the clip bounds keep the estimate robust; treat it as an index, not a
measurement.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import GOOD_WEATHER, PHYSICS as P
from .physics import Vessel, me_power_kw


def _expected_speed_at_csr(v: Vessel, draft_m: float,
                           hs_m: float, wind_kn: float) -> float:
    """Solve P(V) = CSR by bisection (P is strictly increasing in V)."""
    csr_kw = P["csr_fraction_of_mcr"] * v.me_mcr_kw
    lo, hi = 4.0, 20.0
    for _ in range(40):                     # 40 bisections → <0.001 kn error
        mid = 0.5 * (lo + hi)
        if me_power_kw(v, mid, draft_m, hs_m, wind_kn) < csr_kw:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def infer_performance_factor(v: Vessel,
                             ais_obs: pd.DataFrame) -> dict:
    """
    Returns dict with: perf_factor, speed_ratio, n_used, n_total, note.
    perf_factor multiplies predicted ME consumption at fixed speed
    (>1 = worse than fleet average, <1 = better).
    """
    n_total = len(ais_obs)
    obs = ais_obs.copy()

    # Good-weather filter (mirrors the NautIQ AIS tab philosophy)
    mask = (obs["hs_m"] <= GOOD_WEATHER["max_hs_m"]) & \
           (obs["wind_speed_kn"] <= GOOD_WEATHER["max_wind_kn"]) & \
           (obs["speed_sog_kn"] >= 6.0)
    if "current_kn" in obs.columns:
        mask &= obs["current_kn"].abs().fillna(0) <= GOOD_WEATHER["max_abs_current_kn"]
    obs = obs[mask]

    if len(obs) < 5:
        return {"perf_factor": 1.0, "speed_ratio": np.nan,
                "n_used": len(obs), "n_total": n_total,
                "note": ("Fewer than 5 good-weather AIS observations — "
                         "performance factor defaulted to 1.0 (fleet average).")}

    # STW estimate: SOG minus favourable current when available
    stw = obs["speed_sog_kn"] - (obs["current_kn"].fillna(0.0)
                                 if "current_kn" in obs.columns else 0.0)

    ratios = []
    for (_, r), v_obs in zip(obs.iterrows(), stw):
        v_exp = _expected_speed_at_csr(v, float(r["draft_m"]),
                                       float(r["hs_m"]), float(r["wind_speed_kn"]))
        ratios.append(v_obs / v_exp)

    speed_ratio = float(np.median(ratios))
    # Consumption multiplier at fixed speed via the speed-power exponent
    raw_factor = (1.0 / max(speed_ratio, 0.5)) ** P["speed_power_exponent"]
    perf_factor = float(np.clip(raw_factor, P["perf_factor_min"], P["perf_factor_max"]))

    note = ""
    if raw_factor != perf_factor:
        note = (f"Raw factor {raw_factor:.2f} clipped to {perf_factor:.2f} "
                "(config bounds) — inspect the AIS track quality.")
    if speed_ratio > 1.05:
        note += (" Vessel appears FASTER than the fleet prior — she may be "
                 "eco-steaming less than assumed or genuinely well-performing.")
    return {"perf_factor": perf_factor, "speed_ratio": speed_ratio,
            "n_used": len(obs), "n_total": n_total, "note": note.strip()}

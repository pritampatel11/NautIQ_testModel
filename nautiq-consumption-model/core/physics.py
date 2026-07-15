"""
physics.py — The physics PRIOR for main-engine consumption.

Role in the architecture
------------------------
This module predicts ME consumption for ANY vessel from its particulars alone
(no noon reports needed). It is deliberately a *transparent, anchored* model:

    1. Calm-water power: an Admiralty-form power law anchored to the vessel's
       own design point (design speed at CSR power incl. sea margin):

           P_calm(V, T) = P_anchor * (Δ(T)/Δ_design)^(2/3) * (V/V_design)^n

    2. Added power from weather: wind resistance (drag equation) + wave added
       resistance (STAWAVE-1), converted to power through ηD.

    3. SFOC with a parabolic load correction → MT/day.

It is NOT meant to be perfect — its systematic errors (hull-form detail,
fouling, engine ageing, reporting bias) are exactly what the ML residual
layer in models.py learns from the 1,000-vessel noon corpus. Keeping the
prior simple and monotonic guarantees sane extrapolation outside the data.

A full Holtrop-Mennen prior can be swapped in later: any function with the
same signature as `me_power_kw()` will work — the residual model retrains
against whatever prior you give it.

All formulas are documented in docs/CALCULATIONS.md §2 with sources.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .config import PHYSICS as P


# ─────────────────────────────────────────────────────────────────────────────
# Vessel description used by every physics function
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class Vessel:
    """Minimal geometric/engine description derived from a particulars row."""
    imo: int
    dwt: float               # MT
    loa_m: float
    lbp_m: float
    beam_m: float
    depth_m: float
    draft_design_m: float
    me_mcr_kw: float
    design_speed_kn: float
    sfoc_g_kwh: float
    built_year: int

    # ── Derived geometry ────────────────────────────────────────────────────
    @property
    def displacement_design_t(self) -> float:
        """Design displacement from deadweight coefficient (CALC §2.1)."""
        return self.dwt / P["dwt_coeff"]

    @property
    def cb_design(self) -> float:
        """Block coefficient back-calculated at design draft, clipped to a
        physically sensible bulker range."""
        vol = self.displacement_design_t / P["rho_sea"]
        cb = vol / (self.lbp_m * self.beam_m * self.draft_design_m)
        return float(np.clip(cb, 0.70, 0.90))

    def cb_at_draft(self, draft_m: float) -> float:
        """Schneekluth approximation for CB at off-design draft (CALC §2.2):
        CB(T) = 1 - (1 - CB_design) * (T_design / T)^(1/3)."""
        t = max(draft_m, 0.1)
        cb = 1.0 - (1.0 - self.cb_design) * (self.draft_design_m / t) ** (1.0 / 3.0)
        return float(np.clip(cb, 0.55, 0.92))

    def displacement_t(self, draft_m: float) -> float:
        """Displacement at arbitrary draft: Δ = ρ · CB(T) · Lbp · B · T."""
        return (P["rho_sea"] * self.cb_at_draft(draft_m)
                * self.lbp_m * self.beam_m * draft_m)

    @property
    def p_anchor_kw(self) -> float:
        """Calm-water power at (design draft, design speed).
        CSR = csr_fraction * MCR includes a sea margin, so calm-water power
        at the design point is CSR / (1 + sea_margin).  (CALC §2.3)"""
        return P["csr_fraction_of_mcr"] * self.me_mcr_kw / (1.0 + P["sea_margin"])

    def frontal_area_m2(self, draft_m: float) -> float:
        """Transverse windage area ≈ beam × (freeboard + superstructure)."""
        freeboard = max(self.depth_m - draft_m, 1.0)
        return self.beam_m * (freeboard + P["superstructure_height_m"])


# ─────────────────────────────────────────────────────────────────────────────
# 1. Calm-water main-engine power
# ─────────────────────────────────────────────────────────────────────────────

def calm_water_power_kw(v: Vessel, speed_kn, draft_m) -> np.ndarray:
    """
    Admiralty-form anchored power law (CALC §2.3):

        P = P_anchor · (Δ(T)/Δ_design)^(2/3) · (V/V_design)^n

    Vectorised over speed. Returns brake power [kW].
    """
    speed_kn = np.asarray(speed_kn, dtype=float)
    disp_ratio = v.displacement_t(float(draft_m)) / v.displacement_design_t
    speed_ratio = np.maximum(speed_kn, 0.1) / v.design_speed_kn
    return (v.p_anchor_kw
            * disp_ratio ** P["displacement_exponent"]
            * speed_ratio ** P["speed_power_exponent"])


# ─────────────────────────────────────────────────────────────────────────────
# 2. Added resistance from weather → added power
# ─────────────────────────────────────────────────────────────────────────────

def _direction_factor(rel_dir_deg: float | None) -> float:
    """
    Heuristic weighting of added resistance with encounter direction:
    head sector (±45°) → 1.0, beam (45–135°) → 0.5, following → 0.15.
    If direction unknown, assume a mixed-encounter average of 0.7 (CALC §2.5).
    """
    if rel_dir_deg is None or (isinstance(rel_dir_deg, float) and math.isnan(rel_dir_deg)):
        return 0.7
    d = abs(float(rel_dir_deg)) % 360.0
    d = min(d, 360.0 - d)          # fold to 0..180
    if d <= 45.0:
        return 1.0
    if d <= 135.0:
        return 0.5
    return 0.15


def wind_resistance_kn_force(v: Vessel, speed_kn: float, draft_m: float,
                             wind_speed_kn: float,
                             wind_rel_dir_deg: float | None = None) -> float:
    """
    Wind resistance [kN] from the drag equation (CALC §2.4):

        R_wind = ½ · ρ_air · Cd · A_T · V_rel²  ·  f(direction)

    V_rel uses the head-wind convention: relative speed = ship speed + wind
    component. We approximate V_rel = V_ship + wind·cos-weighting through the
    direction factor rather than full vector algebra (leg-averaged inputs
    don't support more precision).
    """
    f = _direction_factor(wind_rel_dir_deg)
    v_ship_ms = speed_kn * 0.5144
    v_wind_ms = max(wind_speed_kn, 0.0) * 0.5144
    v_rel_ms = v_ship_ms + f * v_wind_ms
    area = v.frontal_area_m2(draft_m)
    r_wind = 0.5 * P["rho_air"] * P["wind_cd"] * area * v_rel_ms ** 2   # t·m/s² = kN
    # Subtract the still-air component (already inside the calm-water anchor)
    r_still = 0.5 * P["rho_air"] * P["wind_cd"] * area * v_ship_ms ** 2
    return max(r_wind - r_still, 0.0)


def wave_resistance_kn_force(v: Vessel, hs_m: float,
                             wave_rel_dir_deg: float | None = None) -> float:
    """
    Wave added resistance [kN] via STAWAVE-1 (ISO 15016 simplified method,
    CALC §2.5) with a direction factor:

        R_AW = (1/16) · ρ_sea · g · ζ_A² · B · sqrt(B / L_BWL),  ζ_A = Hs/2

    STAWAVE-1 is formally valid for head seas and moderate wave heights —
    beyond that it is an approximation, which is acceptable because the
    residual model corrects the aggregate weather response from data.
    """
    if hs_m is None or hs_m <= 0:
        return 0.0
    zeta = hs_m / 2.0
    lbwl = 0.90 * v.lbp_m          # waterline entrance length approximation
    r_aw = (1.0 / 16.0) * P["rho_sea"] * P["g"] * zeta ** 2 \
        * v.beam_m * math.sqrt(v.beam_m / lbwl)          # t/s²·m² → kN
    return r_aw * _direction_factor(wave_rel_dir_deg)


def added_power_kw(v: Vessel, speed_kn: float, draft_m: float,
                   hs_m: float, wind_speed_kn: float,
                   wave_rel_dir_deg: float | None = None,
                   wind_rel_dir_deg: float | None = None) -> float:
    """Convert total added resistance to brake power: ΔP = R·V / ηD (CALC §2.6)."""
    r_total_kn = (wave_resistance_kn_force(v, hs_m, wave_rel_dir_deg)
                  + wind_resistance_kn_force(v, speed_kn, draft_m,
                                             wind_speed_kn, wind_rel_dir_deg))
    v_ms = max(speed_kn, 0.1) * 0.5144
    return r_total_kn * v_ms / P["eta_d"]                 # kN·m/s = kW


# ─────────────────────────────────────────────────────────────────────────────
# 3. Power → consumption
# ─────────────────────────────────────────────────────────────────────────────

def sfoc_g_kwh(v: Vessel, power_kw: float) -> float:
    """
    SFOC with parabolic load correction, minimum at 75% MCR (CALC §2.7):

        SFOC(load) = SFOC_ref · (1 + k·((load − 0.75)/0.35)²)
    """
    load = float(np.clip(power_kw / v.me_mcr_kw, 0.10, 1.10))
    return v.sfoc_g_kwh * (1.0 + P["sfoc_load_k"] * ((load - 0.75) / 0.35) ** 2)


def me_power_kw(v: Vessel, speed_kn: float, draft_m: float,
                hs_m: float = 0.0, wind_speed_kn: float = 0.0,
                wave_rel_dir_deg: float | None = None,
                wind_rel_dir_deg: float | None = None) -> float:
    """Total brake power = calm-water + weather-added [kW]."""
    p_calm = float(calm_water_power_kw(v, speed_kn, draft_m))
    p_add = added_power_kw(v, speed_kn, draft_m, hs_m, wind_speed_kn,
                           wave_rel_dir_deg, wind_rel_dir_deg)
    return p_calm + p_add


def me_consumption_mt_day(v: Vessel, speed_kn: float, draft_m: float,
                          hs_m: float = 0.0, wind_speed_kn: float = 0.0,
                          wave_rel_dir_deg: float | None = None,
                          wind_rel_dir_deg: float | None = None) -> float:
    """
    Physics-prior ME consumption [MT/day] (CALC §2.8):

        cons = P · SFOC(P) · 24 / 1e6
    """
    p_kw = me_power_kw(v, speed_kn, draft_m, hs_m, wind_speed_kn,
                       wave_rel_dir_deg, wind_rel_dir_deg)
    return p_kw * sfoc_g_kwh(v, p_kw) * 24.0 / 1.0e6


def vessel_from_row(row) -> Vessel:
    """Build a Vessel object from one row of the validated particulars table.
    Works whether 'imo' is a column or the row's index (after set_index)."""
    imo = int(row["imo"]) if "imo" in row.index else int(row.name)
    return Vessel(
        imo=imo,
        dwt=float(row["dwt"]),
        loa_m=float(row["loa_m"]),
        lbp_m=float(row["lbp_m"]),
        beam_m=float(row["beam_m"]),
        depth_m=float(row["depth_m"]),
        draft_design_m=float(row["draft_design_m"]),
        me_mcr_kw=float(row["me_mcr_kw"]),
        design_speed_kn=float(row["design_speed_kn"]),
        sfoc_g_kwh=float(row["sfoc_g_kwh"]),
        built_year=int(row["built_year"]),
    )

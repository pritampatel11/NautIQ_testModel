"""
run_verification.py — Acceptance test suite for the consumption model.

Run:  python tests/run_verification.py

Covers (see loop-engineering protocol):
  A. Physics invariants (monotonicity, physical plausibility, units)
  B. Validation boundary behaviour (empty file, missing column)
  C. QC cascade catches seeded bad rows
  D. End-to-end training on synthetic fleet; hybrid must beat raw prior
     on GROUPED CV (held-out vessels)
  E. Prediction invariants (bands ordered, positive, monotone in speed,
     weather-inclusive ≥ calm)
  F. Performance factor recovers a seeded slow ship
Exit code 0 = all pass.
"""

from __future__ import annotations

import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from core.cleaning import clean_noon_reports
from core.config import ML, WEATHER_SCENARIOS
from core.features import build_feature_frame, candidate_feature_row
from core.models import train_all
from core.performance_factor import infer_performance_factor
from core.physics import Vessel, calm_water_power_kw, me_consumption_mt_day, vessel_from_row
from core.synthetic import make_candidate_ais, make_fleet, make_noon_reports
from core.validation import ValidationError, validate_noon_reports, validate_particulars
from core.voyage import predict_voyage_consumption, scenario_from_ais, speed_consumption_curve

RESULTS: list[tuple[str, bool, str]] = []


def check(name: str, cond: bool, evidence: str = ""):
    RESULTS.append((name, bool(cond), evidence))
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}  {evidence}")


def main() -> int:
    # ── A. Physics invariants ────────────────────────────────────────────────
    print("\nA. Physics invariants")
    v = Vessel(imo=9999999, dwt=82000, loa_m=229, lbp_m=222, beam_m=32.3,
               depth_m=20.0, draft_design_m=14.4, me_mcr_kw=9930,
               design_speed_kn=14.2, sfoc_g_kwh=175, built_year=2015)

    speeds = np.arange(8, 16.5, 0.5)
    p = calm_water_power_kw(v, speeds, 14.4)
    check("power strictly increasing with speed", bool(np.all(np.diff(p) > 0)),
          f"P(8)={p[0]:.0f} kW → P(16)={p[-1]:.0f} kW")

    p_design = float(calm_water_power_kw(v, 14.2, 14.4))
    expected = 0.80 * 9930 / 1.15
    check("anchor point: P(design V, design T) = CSR/(1+SM)",
          abs(p_design - expected) < 1.0, f"{p_design:.0f} vs {expected:.0f} kW")

    c_laden = me_consumption_mt_day(v, 12.5, 14.4)
    c_ballast = me_consumption_mt_day(v, 12.5, 7.9)
    check("laden consumption > ballast at same speed", c_laden > c_ballast,
          f"laden {c_laden:.1f} vs ballast {c_ballast:.1f} MT/day")
    check("Kamsarmax 12.5 kn laden in plausible range 18–40 MT/day",
          18 < c_laden < 40, f"{c_laden:.1f} MT/day")

    c_calm = me_consumption_mt_day(v, 12.5, 14.4, 0, 0)
    c_sea3 = me_consumption_mt_day(v, 12.5, 14.4, 3.0, 25.0)
    c_sea5 = me_consumption_mt_day(v, 12.5, 14.4, 5.0, 35.0)
    check("weather adds consumption, monotone in severity",
          c_calm < c_sea3 < c_sea5,
          f"{c_calm:.1f} < {c_sea3:.1f} < {c_sea5:.1f} MT/day")
    check("no NaN/Inf in physics outputs",
          all(np.isfinite(x) for x in [c_laden, c_ballast, c_calm, c_sea3, c_sea5]))

    # ── B. Validation boundaries ────────────────────────────────────────────
    print("\nB. Validation boundaries")
    try:
        validate_noon_reports(pd.DataFrame())
        check("empty noon file rejected", False)
    except ValidationError as e:
        check("empty noon file rejected", True, str(e)[:50])

    try:
        validate_noon_reports(pd.DataFrame({"imo": [1], "report_date": ["2026-01-01"]}))
        check("missing columns rejected with named columns", False)
    except ValidationError as e:
        check("missing columns rejected with named columns",
              "speed_obs_kn" in str(e), str(e).splitlines()[0][:70])

    # ── C+D. End-to-end on synthetic fleet ──────────────────────────────────
    print("\nC. QC cascade on synthetic corpus (5% seeded corruption)")
    fleet = make_fleet(48)
    part = validate_particulars(fleet)
    noon_raw = make_noon_reports(part, reports_per_vessel=90, corrupt_share=0.05)
    noon = validate_noon_reports(noon_raw)
    cleaned, audit = clean_noon_reports(noon, part)
    dropped = len(noon) - len(cleaned)
    check("QC drops the seeded bad rows (roughly the corrupt share)",
          0.03 * len(noon) <= dropped <= 0.15 * len(noon),
          f"dropped {dropped}/{len(noon)} ({dropped/len(noon)*100:.1f}%)")
    check("audit trail accounts for every row",
          audit.iloc[-1]["remaining"] == len(cleaned)
          and audit["dropped"].sum() == dropped)

    print("\nD. Training + grouped CV (hybrid must beat raw physics prior)")
    feats = build_feature_frame(cleaned, part)
    models = train_all(feats)
    s = models.summary
    check("grouped-CV runs on held-out vessels", np.isfinite(s["hybrid_mae"]),
          f"prior MAE {s['prior_mae']:.2f} → hybrid MAE {s['hybrid_mae']:.2f} MT/day")
    check("hybrid improves on physics prior (held-out vessels)",
          s["hybrid_mae"] < s["prior_mae"],
          f"improvement {(1 - s['hybrid_mae']/s['prior_mae'])*100:.0f}%")
    check("hybrid MAE below 10% of mean ME consumption",
          s["hybrid_mae"] < 0.10 * s["mean_me_mt_day"],
          f"{s['hybrid_mae']:.2f} vs mean {s['mean_me_mt_day']:.1f} MT/day")

    # ── E. Prediction invariants ────────────────────────────────────────────
    print("\nE. Prediction invariants")
    cand = part.iloc[0]
    vc = vessel_from_row(cand)
    weather = WEATHER_SCENARIOS["Moderate route (typical deep-sea mix)"]
    r = predict_voyage_consumption(models, vc, 12.5, "laden",
                                   vc.draft_design_m * 0.97, 8.0, weather)
    t = r["total"]
    check("bands ordered P50 ≤ P75 ≤ P90",
          t[0.50] <= t[0.75] <= t[0.90],
          f"{t[0.50]:.1f} / {t[0.75]:.1f} / {t[0.90]:.1f} MT/day")
    check("all bands positive and finite",
          all(np.isfinite(x) and x > 0 for x in t.values()))

    r_calm = predict_voyage_consumption(models, vc, 12.5, "laden",
                                        vc.draft_design_m * 0.97, 8.0,
                                        WEATHER_SCENARIOS["Calm water (no weather)"])
    check("weather-inclusive P50 ≥ calm-water P50",
          t[0.50] >= r_calm["total"][0.50] * 0.999,
          f"weather {t[0.50]:.1f} vs calm {r_calm['total'][0.50]:.1f}")

    curve = speed_consumption_curve(models, vc, "laden", vc.draft_design_m * 0.97,
                                    8.0, weather, speeds=np.arange(9, 15.1, 1.0))
    diffs = np.diff(curve["total_p50"].to_numpy())
    check("speed-consumption curve monotonically increasing (P50)",
          bool(np.all(diffs > 0)),
          f"{curve['total_p50'].iloc[0]:.1f} → {curve['total_p50'].iloc[-1]:.1f} MT/day")

    # perf factor scales ME up
    r_worse = predict_voyage_consumption(models, vc, 12.5, "laden",
                                         vc.draft_design_m * 0.97, 8.0,
                                         weather, perf_factor=1.15)
    check("performance factor 1.15 raises ME prediction ~15%",
          abs(r_worse["me"][0.50] / r["me"][0.50] - 1.15) < 0.01,
          f"ratio {r_worse['me'][0.50]/r['me'][0.50]:.3f}")

    # ── F. Performance factor recovery ──────────────────────────────────────
    print("\nF. AIS performance-factor inference")
    slow_ais = make_candidate_ais(cand, n_obs=200, slow_factor=0.93)
    pf = infer_performance_factor(vc, slow_ais)
    check("slow candidate gets factor > 1.05",
          pf["perf_factor"] > 1.05,
          f"factor {pf['perf_factor']:.2f} (speed ratio {pf['speed_ratio']:.3f}, "
          f"n={pf['n_used']}/{pf['n_total']})")

    tiny = slow_ais.head(3)
    pf_tiny = infer_performance_factor(vc, tiny)
    check("too-few observations → neutral factor 1.0 with note",
          pf_tiny["perf_factor"] == 1.0 and "Fewer than 5" in pf_tiny["note"])

    ais_scn = scenario_from_ais(slow_ais)
    check("AIS-derived weather scenario weights sum to 1",
          abs(sum(w for *_, w in ais_scn) - 1.0) < 1e-6,
          f"{len(ais_scn)} states")

    # ── Report ──────────────────────────────────────────────────────────────
    n_pass = sum(1 for _, ok, _ in RESULTS if ok)
    print(f"\n{'='*60}\nRESULT: {n_pass}/{len(RESULTS)} checks passed")
    for name, ok, ev in RESULTS:
        if not ok:
            print(f"  FAILED: {name} — {ev}")
    return 0 if n_pass == len(RESULTS) else 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:
        traceback.print_exc()
        sys.exit(2)

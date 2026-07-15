"""
config.py — Single source of truth for the whole model.

Everything tunable lives here: the input-file column contract, QC thresholds,
physics constants, and ML hyperparameters. If you want to change a filter
limit or a default assumption, change it HERE, not inside the calculation code.
"""

# ─────────────────────────────────────────────────────────────────────────────
# 1. INPUT FILE CONTRACT
#    These are the columns the app expects in the uploaded CSVs.
#    "required" columns must be present; "optional" columns unlock extra
#    features but the model degrades gracefully without them.
# ─────────────────────────────────────────────────────────────────────────────

NOON_REQUIRED = {
    "imo":            "IMO number (7 digits) — links noon report to particulars",
    "report_date":    "Noon report date, YYYY-MM-DD (or anything pandas can parse)",
    "load_condition": "'laden' or 'ballast'",
    "speed_obs_kn":   "Observed average speed over ground for the noon-to-noon leg [kn]",
    "draft_mean_m":   "Mean draft (fwd+aft)/2 for the leg [m]",
    "distance_nm":    "Observed distance over ground for the leg [nm]",
    "steaming_hours": "Steaming hours in the leg [h] (24 for a full sea day)",
    "me_cons_mt":     "Main engine consumption for the leg [MT] (all fuels combined)",
    "ae_cons_mt":     "Auxiliary engine consumption for the leg [MT]",
    "boiler_cons_mt": "Boiler consumption for the leg [MT]",
    "hs_m":           "Significant wave height, leg average [m]",
    "wind_speed_kn":  "True wind speed, leg average [kn]",
}

NOON_OPTIONAL = {
    "current_kn":       "Along-track current, +ve = favourable [kn]. Used to derive STW.",
    "speed_stw_kn":     "Speed through water [kn]. If absent, computed as speed_obs_kn - current_kn.",
    "wind_dir_rel_deg": "Relative wind direction [deg], 0 = head wind, 180 = following.",
    "wave_dir_rel_deg": "Relative wave direction [deg], 0 = head seas, 180 = following.",
    "swell_m":          "Swell height [m] if reported separately from wind sea.",
}

PARTICULARS_REQUIRED = {
    "imo":             "IMO number (7 digits)",
    "vessel_name":     "Vessel name (display only)",
    "dwt":             "Deadweight [MT]",
    "loa_m":           "Length overall [m]",
    "beam_m":          "Beam [m]",
    "draft_design_m":  "Design/summer draft [m]",
    "me_mcr_kw":       "Main engine MCR [kW]",
    "design_speed_kn": "Design/service speed [kn]",
    "built_year":      "Year built",
}

PARTICULARS_OPTIONAL = {
    "vessel_type":     "e.g. 'Bulk Carrier' (display / grouping only)",
    "lbp_m":           "Length between perpendiculars [m]. Default: 0.97 * loa_m.",
    "depth_m":         "Moulded depth [m]. Used for wind area estimate.",
    "draft_ballast_m": "Typical ballast draft [m]. Default: 0.55 * design draft.",
    "sfoc_g_kwh":      "Main engine SFOC at service load [g/kWh]. Default: 175.",
    "me_rpm":          "Main engine RPM (informational).",
}

# AIS observation file for a MARKET candidate (used to infer a performance
# factor when no noon reports exist for that vessel).
AIS_OBS_COLUMNS = {
    "timestamp":     "Observation time (any parseable format)",
    "speed_sog_kn":  "AIS speed over ground [kn]",
    "draft_m":       "AIS-reported draft [m]",
    "hs_m":          "Significant wave height at position [m]",
    "wind_speed_kn": "True wind speed at position [kn]",
    "current_kn":    "(optional) along-track current, +ve favourable [kn]",
}

# ─────────────────────────────────────────────────────────────────────────────
# 2. QC / CLEANING THRESHOLDS  (applied in cleaning.py)
#    Each filter is recorded in an audit trail so you can see exactly what was
#    dropped and why. Tune these to your fleet's reporting quality.
# ─────────────────────────────────────────────────────────────────────────────

QC = {
    # A leg must be a genuine steaming leg, not a port/maneuvering day
    "min_steaming_hours": 16.0,
    "max_steaming_hours": 26.0,      # >26 h means clock/timezone errors
    "min_speed_kn": 6.0,             # below this: drifting / maneuvering
    "max_speed_kn": 18.0,            # above this: bad data for a bulker

    # Speed–distance–time consistency: |distance - speed*hours| tolerance
    "max_dist_speed_mismatch_pct": 10.0,

    # Consumption sanity
    "min_me_cons_mt_day": 2.0,       # ME below this while steaming = bad report
    "max_me_cons_mt_day": 80.0,
    "max_ae_cons_mt_day": 15.0,
    "max_boiler_cons_mt_day": 15.0,

    # Implied SFOC window (uses the physics power estimate; a very generous
    # band that only rejects physically impossible reports)
    "min_implied_sfoc": 120.0,       # g/kWh
    "max_implied_sfoc": 400.0,       # g/kWh — generous: includes fouling+weather

    # Draft plausibility relative to design draft
    "min_draft_ratio": 0.30,
    "max_draft_ratio": 1.10,

    # Weather plausibility
    "max_hs_m": 12.0,
    "max_wind_kn": 60.0,
}

# Good-weather window used when computing calm-water reference behaviour
# (mirrors the filter already used in the NautIQ AIS tab)
GOOD_WEATHER = {
    "max_hs_m": 2.0,
    "max_wind_kn": 16.0,
    "max_abs_current_kn": 1.5,
}

# ─────────────────────────────────────────────────────────────────────────────
# 3. PHYSICS CONSTANTS & DEFAULT ASSUMPTIONS  (used in physics.py)
#    All of these are DOCUMENTED APPROXIMATIONS — the ML residual layer is
#    specifically designed to absorb their systematic error. See
#    docs/CALCULATIONS.md §2 for derivations and sources.
# ─────────────────────────────────────────────────────────────────────────────

PHYSICS = {
    "rho_sea": 1.025,                # t/m3
    "rho_air": 1.226e-3,             # t/m3
    "g": 9.81,                       # m/s2

    # Deadweight coefficient: displacement_design ≈ dwt / DWT_COEFF
    "dwt_coeff": 0.87,

    # Anchor point: at design draft + design speed the ship runs at CSR
    # (Continuous Service Rating) which includes a sea margin. Calm-water
    # power at the design point = CSR / (1 + sea_margin).
    "csr_fraction_of_mcr": 0.80,
    "sea_margin": 0.15,

    # Speed–power exponent P ∝ V^n around the service point (bulkers).
    # Your own benchmark study found values in the 3.0–3.5 band; 3.2 is a
    # sensible fleet default and the residual model corrects per-vessel shape.
    "speed_power_exponent": 3.2,

    # Displacement scaling exponent (Admiralty form): P ∝ Δ^(2/3)
    "displacement_exponent": 2.0 / 3.0,

    # Propulsive efficiency used to convert added RESISTANCE to added POWER
    "eta_d": 0.68,

    # Wind: drag coefficient and frontal-area estimate A_T ≈ beam * air_height
    "wind_cd": 0.85,
    "superstructure_height_m": 12.0,  # effective extra height above deck line

    # SFOC load-correction: SFOC(load) = sfoc_ref * (1 + k*((load-0.75)/0.35)^2)
    "sfoc_ref_default": 175.0,       # g/kWh at ~75% MCR
    "sfoc_load_k": 0.06,

    # Bounds applied to the AIS-inferred performance factor (consumption
    # multiplier at fixed speed) so one noisy track can't produce nonsense
    "perf_factor_min": 0.85,
    "perf_factor_max": 1.40,
}

# ─────────────────────────────────────────────────────────────────────────────
# 4. MACHINE-LEARNING SETTINGS  (used in models.py)
# ─────────────────────────────────────────────────────────────────────────────

ML = {
    "cv_folds": 5,                   # GroupKFold folds, grouped by IMO
    "quantiles": [0.50, 0.75, 0.90], # prediction bands exposed in the app
    "hgb_params": {                  # sklearn HistGradientBoostingRegressor
        "max_iter": 400,
        "learning_rate": 0.06,
        "max_depth": 6,
        "min_samples_leaf": 40,
        "l2_regularization": 1.0,
        "random_state": 42,
    },
    # Features fed to the ME residual model (built in features.py)
    "me_features": [
        "speed_stw_kn", "froude", "draft_ratio", "load_is_laden",
        "dwt", "loa_m", "beam_m", "lb_ratio", "age_years",
        "hs_m", "wind_speed_kn", "wave_head_factor", "wind_head_factor",
        "power_utilisation",
    ],
    "ae_features": ["dwt", "age_years", "load_is_laden", "hs_m"],
    "boiler_features": ["dwt", "age_years", "load_is_laden", "hs_m"],
}

# Preset route-weather scenarios for the weather-inclusive expectation.
# Each is a discrete distribution of (Hs [m], wind [kn], weight).
# You can replace these with route climatology once wired to your Cop-ernicus/
# ERA5 pipeline; the math in voyage.py is agnostic to the source.
WEATHER_SCENARIOS = {
    "Calm water (no weather)": [
        (0.0, 0.0, 1.00),
    ],
    "Benign route (e.g. SE Asia coastal)": [
        (0.5,  6.0, 0.35), (1.0, 10.0, 0.40), (1.8, 15.0, 0.20), (2.8, 22.0, 0.05),
    ],
    "Moderate route (typical deep-sea mix)": [
        (0.8,  8.0, 0.25), (1.5, 13.0, 0.35), (2.5, 19.0, 0.25),
        (3.5, 26.0, 0.10), (4.5, 32.0, 0.05),
    ],
    "Heavy route (e.g. North Pacific winter)": [
        (1.5, 12.0, 0.15), (2.5, 18.0, 0.30), (3.5, 25.0, 0.30),
        (5.0, 33.0, 0.18), (6.5, 42.0, 0.07),
    ],
}

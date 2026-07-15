"""
validation.py — Checks uploaded CSVs against the column contract in config.py.

Fail fast, fail loud: if a required column is missing or a dtype is wrong we
tell the user exactly which column and why, instead of crashing later inside
a calculation.
"""

from __future__ import annotations

import pandas as pd

from .config import (
    NOON_REQUIRED, NOON_OPTIONAL,
    PARTICULARS_REQUIRED, PARTICULARS_OPTIONAL,
)


class ValidationError(Exception):
    """Raised when an uploaded file does not match the expected format."""


def _check_columns(df: pd.DataFrame, required: dict, file_label: str) -> list[str]:
    """Return list of problems (empty = OK) for missing required columns."""
    problems = []
    cols = {c.strip().lower() for c in df.columns}
    for col in required:
        if col not in cols:
            problems.append(f"{file_label}: missing required column '{col}' — {required[col]}")
    return problems


def _normalise_headers(df: pd.DataFrame) -> pd.DataFrame:
    """Lower-case and strip column headers so 'IMO ' matches 'imo'."""
    df = df.copy()
    df.columns = [c.strip().lower() for c in df.columns]
    return df


def validate_noon_reports(df: pd.DataFrame) -> pd.DataFrame:
    """
    Validate + coerce the noon report file.
    Returns a cleaned-header DataFrame with numeric columns coerced.
    Raises ValidationError with a full list of problems if invalid.
    """
    if df is None or len(df) == 0:
        raise ValidationError("Noon report file is empty.")

    df = _normalise_headers(df)
    problems = _check_columns(df, NOON_REQUIRED, "noon_reports")
    if problems:
        raise ValidationError("\n".join(problems))

    # Coerce numerics; anything unparseable becomes NaN and is dropped in QC
    numeric_cols = [
        "speed_obs_kn", "draft_mean_m", "distance_nm", "steaming_hours",
        "me_cons_mt", "ae_cons_mt", "boiler_cons_mt", "hs_m", "wind_speed_kn",
    ] + [c for c in NOON_OPTIONAL if c in df.columns and c not in ("load_condition",)]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    df["imo"] = pd.to_numeric(df["imo"], errors="coerce").astype("Int64")
    df["report_date"] = pd.to_datetime(df["report_date"], errors="coerce")
    df["load_condition"] = (
        df["load_condition"].astype(str).str.strip().str.lower()
    )

    bad_load = ~df["load_condition"].isin(["laden", "ballast"])
    if bad_load.all():
        raise ValidationError(
            "noon_reports: column 'load_condition' must contain 'laden' or 'ballast' "
            f"(found values like: {df['load_condition'].unique()[:5].tolist()})"
        )
    return df


def validate_particulars(df: pd.DataFrame) -> pd.DataFrame:
    """Validate + coerce the vessel particulars file and fill derivable defaults."""
    if df is None or len(df) == 0:
        raise ValidationError("Vessel particulars file is empty.")

    df = _normalise_headers(df)
    problems = _check_columns(df, PARTICULARS_REQUIRED, "vessel_particulars")
    if problems:
        raise ValidationError("\n".join(problems))

    numeric_cols = [
        "dwt", "loa_m", "beam_m", "draft_design_m", "me_mcr_kw",
        "design_speed_kn", "built_year",
    ] + [c for c in PARTICULARS_OPTIONAL if c in df.columns and c != "vessel_type"]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    df["imo"] = pd.to_numeric(df["imo"], errors="coerce").astype("Int64")

    # Fill derivable optionals with documented defaults (see CALCULATIONS.md §2.1)
    if "lbp_m" not in df.columns:
        df["lbp_m"] = df["loa_m"] * 0.97
    df["lbp_m"] = df["lbp_m"].fillna(df["loa_m"] * 0.97)

    if "draft_ballast_m" not in df.columns:
        df["draft_ballast_m"] = df["draft_design_m"] * 0.55
    df["draft_ballast_m"] = df["draft_ballast_m"].fillna(df["draft_design_m"] * 0.55)

    if "sfoc_g_kwh" not in df.columns:
        df["sfoc_g_kwh"] = 175.0
    df["sfoc_g_kwh"] = df["sfoc_g_kwh"].fillna(175.0)

    if "depth_m" not in df.columns:
        df["depth_m"] = df["draft_design_m"] * 1.45   # typical bulker D/T ratio
    df["depth_m"] = df["depth_m"].fillna(df["draft_design_m"] * 1.45)

    # Drop rows whose required numbers are unusable
    df = df.dropna(subset=["imo", "dwt", "loa_m", "beam_m", "draft_design_m",
                           "me_mcr_kw", "design_speed_kn"])
    if len(df) == 0:
        raise ValidationError("vessel_particulars: no rows with usable numeric values.")
    return df


def validate_ais_observations(df: pd.DataFrame) -> pd.DataFrame:
    """Validate the optional market-candidate AIS observation file."""
    if df is None or len(df) == 0:
        raise ValidationError("AIS observations file is empty.")
    df = _normalise_headers(df)
    needed = ["speed_sog_kn", "draft_m", "hs_m", "wind_speed_kn"]
    missing = [c for c in needed if c not in df.columns]
    if missing:
        raise ValidationError(f"ais_observations: missing columns {missing}")
    for col in needed + (["current_kn"] if "current_kn" in df.columns else []):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["speed_sog_kn", "draft_m"])
    if len(df) == 0:
        raise ValidationError("ais_observations: no usable rows after parsing.")
    return df

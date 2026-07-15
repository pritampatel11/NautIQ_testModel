"""
app.py — NautIQ Consumption Model (test bench)

Streamlit front-end for the physics + ML consumption prediction pipeline.
Run with:   streamlit run app.py

Workflow (left-to-right through the tabs):
  1. Data      — download templates, upload noon reports + particulars,
                 or generate a demo dataset instantly.
  2. QC        — see exactly which rows were dropped and why.
  3. Train     — fit the models; inspect vessel-grouped CV metrics.
  4. Predict   — pick/enter a market candidate, get weather-inclusive
                 consumption at any speed with P50/P75/P90 bands,
                 optionally compare against a CP table.
  5. Methodology — the calculation documentation, rendered in-app.

All heavy lifting lives in core/ — this file is UI only.
"""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from core.cleaning import clean_noon_reports
from core.config import (AIS_OBS_COLUMNS, NOON_OPTIONAL, NOON_REQUIRED,
                         PARTICULARS_OPTIONAL, PARTICULARS_REQUIRED,
                         WEATHER_SCENARIOS)
from core.features import build_feature_frame
from core.models import TrainedModels, train_all
from core.performance_factor import infer_performance_factor
from core.physics import vessel_from_row
from core.synthetic import make_candidate_ais, make_fleet, make_noon_reports
from core.validation import (ValidationError, validate_ais_observations,
                             validate_noon_reports, validate_particulars)
from core.voyage import (predict_voyage_consumption, scenario_from_ais,
                         speed_consumption_curve)

st.set_page_config(page_title="NautIQ Consumption Model", page_icon="⚓",
                   layout="wide")

ROOT = Path(__file__).parent
TEMPLATE_DIR = ROOT / "templates"

# ─────────────────────────────────────────────────────────────────────────────
# Session state
# ─────────────────────────────────────────────────────────────────────────────
for key in ["noon", "particulars", "cleaned", "audit", "features", "models"]:
    st.session_state.setdefault(key, None)


def df_download(df: pd.DataFrame, label: str, filename: str):
    st.download_button(label, df.to_csv(index=False).encode(),
                       file_name=filename, mime="text/csv")


st.title("⚓ NautIQ Consumption Model — Test Bench")
st.caption(
    "Physics prior + fleet-learned residual. Predicts weather-inclusive vessel "
    "consumption at any speed for market candidates (AIS-only vessels), trained "
    "on your noon-report corpus. **Runs alongside NautIQ — no existing code is touched.**"
)

tab_data, tab_qc, tab_train, tab_pred, tab_doc = st.tabs(
    ["1 · Data", "2 · QC & Cleaning", "3 · Train", "4 · Predict", "5 · Methodology"])

# ═════════════════════════════════════════════════════════════════════════════
# TAB 1 — DATA
# ═════════════════════════════════════════════════════════════════════════════
with tab_data:
    st.subheader("Input format")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**noon_reports.csv** — one row per noon-to-noon steaming leg")
        spec = pd.DataFrame(
            [{"column": k, "required": "✅", "meaning": v} for k, v in NOON_REQUIRED.items()] +
            [{"column": k, "required": "optional", "meaning": v} for k, v in NOON_OPTIONAL.items()])
        st.dataframe(spec, hide_index=True, height=280)
    with c2:
        st.markdown("**vessel_particulars.csv** — one row per IMO")
        spec2 = pd.DataFrame(
            [{"column": k, "required": "✅", "meaning": v} for k, v in PARTICULARS_REQUIRED.items()] +
            [{"column": k, "required": "optional", "meaning": v} for k, v in PARTICULARS_OPTIONAL.items()])
        st.dataframe(spec2, hide_index=True, height=280)

    st.markdown("Download blank templates:")
    t1, t2, t3 = st.columns(3)
    with t1:
        df_download(pd.read_csv(TEMPLATE_DIR / "noon_reports_template.csv"),
                    "📄 noon_reports_template.csv", "noon_reports_template.csv")
    with t2:
        df_download(pd.read_csv(TEMPLATE_DIR / "vessel_particulars_template.csv"),
                    "📄 vessel_particulars_template.csv", "vessel_particulars_template.csv")
    with t3:
        df_download(pd.read_csv(TEMPLATE_DIR / "ais_observations_template.csv"),
                    "📄 ais_observations_template.csv", "ais_observations_template.csv")

    st.divider()
    st.subheader("Load data")
    up1, up2 = st.columns(2)
    with up1:
        f_noon = st.file_uploader("Upload noon_reports.csv", type="csv")
    with up2:
        f_part = st.file_uploader("Upload vessel_particulars.csv", type="csv")

    if f_noon and f_part:
        try:
            st.session_state.noon = validate_noon_reports(pd.read_csv(f_noon))
            st.session_state.particulars = validate_particulars(pd.read_csv(f_part))
            st.success(f"Loaded {len(st.session_state.noon):,} noon reports across "
                       f"{st.session_state.particulars['imo'].nunique():,} vessels. "
                       "→ Go to tab 2.")
        except ValidationError as e:
            st.error(f"Validation failed:\n\n{e}")

    st.markdown("**— or —**")
    demo_n = st.slider("Demo fleet size (vessels)", 12, 120, 48, step=12,
                       help="Synthetic bulkers across Handysize→Newcastlemax with "
                            "built-in fouling, weather response and 5% corrupted rows.")
    if st.button("🎲 Generate demo dataset", type="primary"):
        with st.spinner("Simulating fleet and noon reports..."):
            fleet = make_fleet(demo_n)
            st.session_state.particulars = validate_particulars(fleet)
            st.session_state.noon = validate_noon_reports(
                make_noon_reports(st.session_state.particulars, reports_per_vessel=90))
        st.success(f"Demo data ready: {len(st.session_state.noon):,} reports, "
                   f"{demo_n} vessels. → Go to tab 2.")

    if st.session_state.noon is not None:
        with st.expander("Preview loaded noon reports"):
            st.dataframe(st.session_state.noon.head(50))

# ═════════════════════════════════════════════════════════════════════════════
# TAB 2 — QC
# ═════════════════════════════════════════════════════════════════════════════
with tab_qc:
    if st.session_state.noon is None:
        st.info("Load data in tab 1 first.")
    else:
        if st.button("Run QC cascade", type="primary") or st.session_state.cleaned is not None:
            if st.session_state.cleaned is None:
                with st.spinner("Cleaning (includes per-row physics checks)..."):
                    st.session_state.cleaned, st.session_state.audit = \
                        clean_noon_reports(st.session_state.noon,
                                           st.session_state.particulars)
            cleaned, audit = st.session_state.cleaned, st.session_state.audit
            kept_pct = len(cleaned) / max(audit.iloc[0]["remaining"], 1) * 100
            c1, c2, c3 = st.columns(3)
            c1.metric("Input rows", f"{audit.iloc[0]['remaining']:,}")
            c2.metric("Rows kept", f"{len(cleaned):,}", f"{kept_pct:.1f}%")
            c3.metric("Vessels", f"{cleaned['imo'].nunique():,}")

            st.markdown("**Audit trail** — every dropped row accounted for "
                        "(thresholds in `core/config.py → QC`):")
            st.dataframe(audit, hide_index=True)

            fig = go.Figure(go.Waterfall(
                x=audit["step"], y=[audit.iloc[0]["remaining"]] + (-audit["dropped"].iloc[1:]).tolist(),
                measure=["absolute"] + ["relative"] * (len(audit) - 1)))
            fig.update_layout(title="QC waterfall", height=380,
                              margin=dict(t=40, b=10))
            st.plotly_chart(fig, width="stretch")

            with st.expander("Distributions of the cleaned corpus"):
                d1, d2 = st.columns(2)
                with d1:
                    st.plotly_chart(go.Figure(go.Histogram(x=cleaned["speed_stw_kn"]))
                                    .update_layout(title="STW [kn]", height=300),
                                    width="stretch")
                with d2:
                    st.plotly_chart(go.Figure(go.Histogram(x=cleaned["me_mt_day"]))
                                    .update_layout(title="ME [MT/day]", height=300),
                                    width="stretch")

# ═════════════════════════════════════════════════════════════════════════════
# TAB 3 — TRAIN
# ═════════════════════════════════════════════════════════════════════════════
with tab_train:
    if st.session_state.cleaned is None:
        st.info("Run QC in tab 2 first.")
    else:
        st.markdown(
            "Trains three models: **ME residual** (gradient boosting on "
            "`ln(actual/physics-prior)`, median + P75 + P90 quantile heads), "
            "**AE** and **boiler** (direct MT/day quantile models). Validation is "
            "**GroupKFold by IMO** — scored only on vessels the model never saw, "
            "which is exactly the market-candidate situation.")
        if st.button("🎓 Train models", type="primary"):
            with st.spinner("Feature engineering + grouped CV + final fit "
                            "(a few minutes on large corpora)..."):
                st.session_state.features = build_feature_frame(
                    st.session_state.cleaned, st.session_state.particulars)
                st.session_state.models = train_all(st.session_state.features)
            st.success("Training complete.")

        if st.session_state.models is not None:
            m: TrainedModels = st.session_state.models
            s = m.summary
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Training rows", f"{s['n_rows']:,}")
            c2.metric("Vessels", f"{s['n_vessels']:,}")
            c3.metric("Physics-prior MAE", f"{s['prior_mae']:.2f} MT/day")
            improvement = (1 - s["hybrid_mae"] / s["prior_mae"]) * 100 if s["prior_mae"] else 0
            c4.metric("Hybrid MAE (held-out vessels)", f"{s['hybrid_mae']:.2f} MT/day",
                      f"-{improvement:.0f}% vs prior")
            st.markdown("**Per-fold cross-validation report:**")
            st.dataframe(m.cv_report, hide_index=True)

            # Residual scatter: prior vs actual coloured by hybrid error
            f = st.session_state.features
            fig = go.Figure()
            fig.add_trace(go.Scattergl(x=f["me_prior_mt_day"], y=f["me_mt_day"],
                                       mode="markers", marker=dict(size=4, opacity=0.3),
                                       name="reports"))
            lim = float(max(f["me_mt_day"].max(), f["me_prior_mt_day"].max()))
            fig.add_trace(go.Scatter(x=[0, lim], y=[0, lim], mode="lines",
                                     name="1:1", line=dict(dash="dash")))
            fig.update_layout(title="Physics prior vs actual ME consumption "
                                    "(scatter around 1:1 = what the residual model learns)",
                              xaxis_title="Prior [MT/day]", yaxis_title="Actual [MT/day]",
                              height=450)
            st.plotly_chart(fig, width="stretch")

# ═════════════════════════════════════════════════════════════════════════════
# TAB 4 — PREDICT
# ═════════════════════════════════════════════════════════════════════════════
with tab_pred:
    if st.session_state.models is None:
        st.info("Train models in tab 3 first.")
    else:
        models: TrainedModels = st.session_state.models
        part = st.session_state.particulars

        st.subheader("Market candidate")
        src = st.radio("Vessel source", ["Pick from particulars file", "Enter manually"],
                       horizontal=True)
        if src == "Pick from particulars file":
            sel = st.selectbox("Vessel",
                               part["imo"].astype(str) + " — " + part["vessel_name"])
            row = part[part["imo"].astype(str) == sel.split(" — ")[0]].iloc[0]
        else:
            e1, e2, e3, e4 = st.columns(4)
            row = pd.Series({
                "imo": 9999999, "vessel_name": "MANUAL ENTRY",
                "dwt": e1.number_input("DWT [MT]", 20000.0, 250000.0, 82000.0, 1000.0),
                "loa_m": e2.number_input("LOA [m]", 100.0, 340.0, 229.0),
                "beam_m": e3.number_input("Beam [m]", 20.0, 55.0, 32.3),
                "draft_design_m": e4.number_input("Design draft [m]", 8.0, 20.0, 14.4),
                "me_mcr_kw": e1.number_input("ME MCR [kW]", 3000.0, 25000.0, 9930.0, 100.0),
                "design_speed_kn": e2.number_input("Design speed [kn]", 11.0, 17.0, 14.2),
                "built_year": int(e3.number_input("Built year", 1995, 2026, 2015)),
                "sfoc_g_kwh": e4.number_input("SFOC [g/kWh]", 155.0, 200.0, 175.0),
            })
            row["lbp_m"] = row["loa_m"] * 0.97
            row["depth_m"] = row["draft_design_m"] * 1.45
            row["draft_ballast_m"] = row["draft_design_m"] * 0.55
        vessel = vessel_from_row(row)
        age = max(2026 - vessel.built_year, 0)

        st.subheader("Operating point")
        o1, o2, o3 = st.columns(3)
        speed = o1.number_input("Median AIS speed (STW) [kn]", 7.0, 17.0, 12.5, 0.1,
                                help="The normalized median STW from your NautIQ AIS tab.")
        load = o2.selectbox("Load condition", ["laden", "ballast"])
        draft_default = (vessel.draft_design_m * 0.97 if load == "laden"
                         else float(row.get("draft_ballast_m",
                                            vessel.draft_design_m * 0.55)))
        draft = o3.number_input("Draft [m]", 3.0, 21.0, round(draft_default, 1), 0.1)

        st.subheader("Route weather")
        w1, w2 = st.columns([1, 1])
        with w1:
            scenario_name = st.selectbox("Weather scenario", list(WEATHER_SCENARIOS))
            weather_states = WEATHER_SCENARIOS[scenario_name]
        with w2:
            st.markdown("**Optional — candidate AIS history** (infers vessel-specific "
                        "performance factor + her actual weather exposure)")
            f_ais = st.file_uploader("ais_observations.csv", type="csv", key="ais_up")
            use_demo_ais = st.checkbox("Use demo AIS track (fouled ship, ~6% slow)")

        perf_factor, pf_info = 1.0, None
        if f_ais or use_demo_ais:
            try:
                ais = (validate_ais_observations(pd.read_csv(f_ais)) if f_ais
                       else make_candidate_ais(row))
                pf_info = infer_performance_factor(vessel, ais)
                perf_factor = pf_info["perf_factor"]
                if st.checkbox("Use this vessel's own AIS weather exposure as the scenario"):
                    weather_states = scenario_from_ais(ais)
                    scenario_name = "From candidate AIS history"
            except ValidationError as e:
                st.error(str(e))

        if pf_info:
            st.info(f"**Performance factor: ×{perf_factor:.2f}** "
                    f"(speed ratio {pf_info['speed_ratio']:.3f} vs fleet prior, "
                    f"{pf_info['n_used']}/{pf_info['n_total']} good-weather obs used). "
                    f"{pf_info['note']}")

        st.divider()
        if st.button("🔮 Predict consumption", type="primary"):
            with st.spinner("Running physics + residual model across weather states..."):
                res = predict_voyage_consumption(models, vessel, speed, load, draft,
                                                 age, weather_states, perf_factor)
                curve = speed_consumption_curve(models, vessel, load, draft, age,
                                                weather_states, perf_factor)

            st.markdown(f"### Expected consumption at **{speed:.1f} kn** "
                        f"({load}, {scenario_name})")
            b1, b2, b3, b4 = st.columns(4)
            b1.metric("Total P50", f"{res['total'][0.50]:.1f} MT/day")
            b2.metric("Total P75", f"{res['total'][0.75]:.1f} MT/day")
            b3.metric("Total P90 (bunker planning)", f"{res['total'][0.90]:.1f} MT/day")
            b4.metric("Split P50 (ME + AE + boiler)",
                      f"{res['me'][0.50]:.1f} + {res['ae'][0.50]:.1f} + "
                      f"{res['boiler'][0.50]:.1f}")

            fig = go.Figure()
            fig.add_trace(go.Scatter(x=curve["speed_kn"], y=curve["total_p90"],
                                     line=dict(width=0), showlegend=False))
            fig.add_trace(go.Scatter(x=curve["speed_kn"], y=curve["total_p50"],
                                     fill="tonexty", name="P50–P90 band",
                                     line=dict(color="#1f77b4")))
            fig.add_trace(go.Scatter(x=[speed], y=[res["total"][0.50]], mode="markers",
                                     marker=dict(size=12, color="crimson"),
                                     name="Your operating point"))
            fig.update_layout(title="Weather-inclusive total consumption vs speed",
                              xaxis_title="STW [kn]", yaxis_title="Total [MT/day]",
                              height=450)
            st.plotly_chart(fig, width="stretch")

            with st.expander("Per-weather-state breakdown"):
                st.dataframe(res["breakdown"], hide_index=True)

            st.subheader("Optional: compare against CP description")
            st.caption("Paste the CP speed/consumption pairs to see warranted vs "
                       "predicted — over-described vessels show a positive gap.")
            cp_text = st.text_area("speed_kn,cons_mt_day (one pair per line)",
                                   "12.5,26.0\n13.5,30.5\n14.0,33.0", height=100)
            try:
                cp = pd.read_csv(io.StringIO("speed_kn,cons_mt_day\n" + cp_text))
                cp["predicted_p50"] = np.interp(cp["speed_kn"], curve["speed_kn"],
                                                curve["total_p50"])
                cp["gap_mt_day"] = cp["predicted_p50"] - cp["cons_mt_day"]
                cp["gap_pct"] = cp["gap_mt_day"] / cp["cons_mt_day"] * 100
                st.dataframe(cp.round(2), hide_index=True)
            except Exception:
                st.warning("Could not parse CP pairs — use `speed,consumption` per line.")

# ═════════════════════════════════════════════════════════════════════════════
# TAB 5 — METHODOLOGY
# ═════════════════════════════════════════════════════════════════════════════
with tab_doc:
    st.markdown((ROOT / "docs" / "CALCULATIONS.md").read_text())

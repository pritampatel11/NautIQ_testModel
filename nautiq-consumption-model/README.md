# NautIQ Consumption Model — Test Bench

Standalone Python/Streamlit app that predicts a market vessel's
**weather-inclusive total consumption (ME + AE + boiler) at any speed** —
including at the median AIS speed — using a **physics prior + ML residual**
trained on your noon-report corpus. Built to be tested **alongside** NautIQ;
no existing NautIQ code is touched.

## Quick start

```bash
# 1. (recommended) fresh virtual environment, Python 3.10+
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# 2. install dependencies
pip install -r requirements.txt

# 3. run the app
streamlit run app.py
```

The browser opens at `http://localhost:8501`. Click **"Generate demo dataset"**
in tab 1 to try the full pipeline immediately without any files.

## Testing with your real data

1. In **tab 1 · Data**, download `noon_reports_template.csv` and
   `vessel_particulars_template.csv` — the column tables in the app describe
   every field (required vs optional).
2. Export your noon reports into that format (one row per noon-to-noon
   steaming leg; ME / AE / boiler consumption as **separate** columns; leg-mean
   Hs and wind).
3. Upload both files → **tab 2** run QC (audit trail shows exactly what was
   dropped and why; thresholds in `core/config.py → QC`) → **tab 3** train
   (vessel-grouped cross-validation report) → **tab 4** predict for any market
   candidate.
4. Optionally upload the candidate's AIS history
   (`ais_observations_template.csv` format) to infer her vessel-specific
   performance factor and use her real weather exposure as the route scenario.

## Verification

```bash
python tests/run_verification.py
```

21 acceptance checks: physics invariants (monotonicity, plausible magnitudes,
anchor point), validation boundaries, QC catching seeded bad rows, grouped-CV
improvement of the hybrid over the raw prior on held-out vessels, prediction
band ordering, and performance-factor recovery of a seeded slow ship.

## Project layout

```
app.py                       Streamlit UI (UI only — no calculations here)
core/
  config.py                  ALL tunables: column contract, QC thresholds,
                             physics constants, ML settings, weather scenarios
  validation.py              upload schema checks (fail fast, named columns)
  cleaning.py                QC cascade with audit trail
  physics.py                 physics prior: anchored power law + STAWAVE-1
                             wave + wind resistance + SFOC → MT/day
  features.py                feature engineering (Froude, draft ratio, ...)
  models.py                  ME residual GBM + AE + boiler quantile models,
                             GroupKFold-by-IMO cross-validation
  performance_factor.py      AIS-only vessel individualisation
  voyage.py                  weather-inclusive expectation, speed curves
  synthetic.py               demo fleet/noon-report generator
docs/CALCULATIONS.md         full methodology with every formula & assumption
templates/                   example CSVs in the exact expected format
tests/run_verification.py    acceptance test suite
```

## Where this goes next

- Replace the anchored power-law prior with your full Holtrop-Mennen engine
  (drop-in: match the `me_power_kw()` signature).
- Feed real route climatology (ERA5) into the weather states.
- Export trained model as a service NautIQ's CP tab calls, turning the CP
  table into a *claim to be audited* (predicted vs warranted gap).

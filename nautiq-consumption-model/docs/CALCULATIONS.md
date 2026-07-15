# NautIQ Consumption Model — Calculation Methodology

**Purpose.** Predict a market vessel's total fuel consumption (ME + AE + boiler,
MT/day) at any speed — in particular at the **median AIS speed** — as a
**weather-inclusive voyage figure**, replacing the current approach of anchoring
a generic quadratic to the least-cost CP consumption.

**Architecture in one line:**

```
prediction = physics_prior(particulars, speed, draft, weather)
           × exp( ML_residual(features) )          ← learned from 1,000-vessel noon corpus
           × performance_factor(candidate AIS)     ← individualises the market vessel
           , averaged over the route weather distribution
           + AE_model + boiler_model
```

Why this shape: the physics prior guarantees sane, monotonic extrapolation;
the residual model captures everything the simple physics misses (hull-form
detail, engine ageing, weather response shape, reporting behaviour); the
performance factor personalises a vessel we have no fuel data for; and the
weather averaging turns a curve into a voyage expectation.

---

## 1. Training data: noon-report QC (`core/cleaning.py`)

One training row = one noon-to-noon steaming leg. Filters (thresholds in
`core/config.py → QC`), each recorded in an audit trail:

| # | Filter | Rationale |
|---|--------|-----------|
| 1 | Required values present, IMO in particulars | can't model without them |
| 2 | 16 ≤ steaming hours ≤ 26 | reject port/maneuvering/clock-error days |
| 3 | 6 ≤ speed ≤ 18 kn | genuine steaming for a bulker |
| 4 | \|distance − speed·hours\| ≤ 10 % | internal consistency of the report |
| 5 | ME 2–80, AE ≤ 15, boiler ≤ 15 MT/day | consumption sanity |
| 6 | Hs ≤ 12 m, wind ≤ 60 kn | weather plausibility |
| 7 | 0.30 ≤ T/T_design ≤ 1.10 | draft plausibility |
| 8 | 120 ≤ implied SFOC ≤ 400 g/kWh | physical-possibility check: implied SFOC = ME·10⁶/24/P_physics. The band is deliberately wide — it only rejects impossible reports, never merely fouled/heavy-weather ones |

Derived per row: `me_mt_day = me_cons_mt / (steaming_hours/24)` (same for
AE/boiler); STW = reported STW, else SOG − favourable current, else SOG.

---

## 2. Physics prior for ME consumption (`core/physics.py`)

The prior needs **only IHS-type particulars**, so it works for any market IMO.

### 2.1 Displacement & block coefficient
- Design displacement: `Δ_design = DWT / 0.87` (typical bulker deadweight
  coefficient; config `dwt_coeff`).
- Block coefficient at design draft back-calculated:
  `CB = (Δ/ρ) / (Lbp·B·T_design)`, clipped to 0.70–0.90.
- Defaults when optional particulars are missing: `Lbp = 0.97·LOA`,
  `D = 1.45·T_design`, ballast draft `= 0.55·T_design`, SFOC = 175 g/kWh.

### 2.2 Off-design draft (Schneekluth approximation)
```
CB(T) = 1 − (1 − CB_design) · (T_design / T)^(1/3)
Δ(T)  = ρ · CB(T) · Lbp · B · T
```

### 2.3 Calm-water power — anchored Admiralty form
```
P_calm(V, T) = P_anchor · (Δ(T)/Δ_design)^(2/3) · (V/V_design)^n ,   n = 3.2
P_anchor     = CSR / (1 + sea margin) = 0.80·MCR / 1.15
```
Interpretation: at design draft and design speed the ship absorbs her CSR,
which includes a 15 % sea margin; stripping the margin gives the calm-water
anchor. The exponent n = 3.2 is a fleet default for bulkers (consistent with
the power-speed exponent band found in your own Holtrop-Mennen benchmark
study); per-vessel deviation from both the exponent and the anchor is exactly
what the residual model learns. **Swap-in point:** any function with the
signature of `me_power_kw()` (e.g. full Holtrop-Mennen) can replace this
prior; the residual layer retrains against whatever prior it is given.

### 2.4 Wind added resistance
```
R_wind = ½ ρ_air Cd A_T (V_ship + f·V_wind)²  −  ½ ρ_air Cd A_T V_ship²
A_T    = B · (freeboard + 12 m superstructure) ,  Cd = 0.85
```
The still-air term is subtracted because it is already inside the calm-water
anchor. `f` is the direction factor of §2.5.

### 2.5 Wave added resistance — STAWAVE-1 (ISO 15016 simplified)
```
R_AW = (1/16) · ρ_sea · g · (Hs/2)² · B · √(B / L_BWL) ,  L_BWL ≈ 0.90·Lbp
```
Direction factor applied to both wave and wind terms:
head sector ±45° → 1.0, beam 45–135° → 0.5, following → 0.15,
unknown direction → 0.7 (leg-average mixed encounter).
STAWAVE-1 is formally a head-sea, moderate-sea method — beyond that it is an
approximation whose aggregate error the residual model corrects from data.

### 2.6 Added power
`ΔP = (R_AW + R_wind) · V / ηD` with ηD = 0.68.

### 2.7 SFOC load correction
```
SFOC(load) = SFOC_ref · (1 + 0.06·((load − 0.75)/0.35)²) ,  load = P/MCR
```
Parabolic bathtub with minimum at 75 % MCR — a standard 2-stroke shape.

### 2.8 Consumption
`ME [MT/day] = P · SFOC(P) · 24 / 10⁶`.

---

## 3. The learned residual (`core/features.py`, `core/models.py`)

### 3.1 Target
```
r = ln( ME_actual / ME_prior )        →  prediction: ME = prior · exp(r̂)
```
Multiplicative in consumption, dimensionless, symmetric, and bounded behaviour
under extrapolation (exp(r̂) is just a multiplier on a physically sane curve).

### 3.2 Features
Physically meaningful combinations rather than raw columns, so a Handysize and
a Newcastlemax share a feature space: STW, **Froude number**, draft ratio,
laden flag, DWT, LOA, beam, L/B, vessel age, Hs, wind speed, wave/wind head
factors (cos of relative direction), **power utilisation** (P_prior/MCR).

### 3.3 Model
`HistGradientBoostingRegressor` (sklearn's LightGBM-class algorithm — swap to
LightGBM later without changing the interface). One squared-loss model for the
central estimate plus **quantile-loss heads at τ = 0.50 / 0.75 / 0.90** for
honest prediction bands.

### 3.4 Validation — the honest number
**GroupKFold grouped by IMO**: every fold scores the model on vessels it never
saw during training. This simulates the market-candidate situation and is the
*only* fair test — a random row split leaks vessel identity and inflates
accuracy. The report shows physics-prior MAE vs hybrid MAE per fold, so the
value added by the ML layer is explicit. (On the synthetic demo corpus the
hybrid improves the prior MAE by ≈ 40 % on held-out vessels.)

---

## 4. AE and boiler models (`core/models.py`)

Separate quantile GBMs on MT/day directly:
- **AE** ~ f(DWT, age, load condition, Hs) — hotel + machinery load, mostly
  speed-independent.
- **Boiler** ~ f(DWT, age, load condition, Hs) — dominated by load condition
  (tank heating / cargo-ops patterns differ laden vs ballast).

Keeping these out of the speed curve is what the current generic CP quadratic
gets structurally wrong: it smears speed-independent fuel into the
speed-dependent shape.

---

## 5. Performance factor from AIS (`core/performance_factor.py`)

For a market candidate we never see fuel — but AIS reveals whether she is fast
or slow for her type:

1. Filter her AIS history to the good-weather window (Hs ≤ 2 m, wind ≤ 16 kn,
   \|current\| ≤ 1.5 kn — same philosophy as the NautIQ AIS tab).
2. Per observation, solve `P_physics(V_exp, draft, weather) = CSR` for the
   expected speed of a fleet-average sister (bisection; the curve is monotone).
3. Speed ratio `r = median(V_obs / V_exp)`.
4. Convert to a **consumption multiplier at fixed speed** through the
   speed-power exponent: `perf_factor = (1/r)^n`.
5. Clip to [0.85, 1.40] so one noisy track cannot produce nonsense.

**Stated assumption:** the vessel steams near CSR in good weather. Median over
many observations + clipping keeps this robust; treat the factor as an index,
not a measurement. Fewer than 5 usable observations → factor defaults to 1.0
with a warning.

---

## 6. Weather-inclusive voyage expectation (`core/voyage.py`)

The route weather is a discrete distribution of states `(Hs_i, wind_i, w_i)`,
from either a preset scenario (`config.WEATHER_SCENARIOS`) or the candidate's
own AIS weather exposure (quantile-binned). The full pipeline runs per state
and is probability-weighted:

```
E[cons](V) = Σ_i  w_i · [ ME(V, Hs_i, wind_i) + AE(Hs_i) + boiler(Hs_i) ]
```

P50/P75/P90 are propagated per state and averaged the same way — they
represent model uncertainty at the expected weather ("P90 = plan bunkers at
this figure"). The math is agnostic to the weather source, so an ERA5/route
climatology feed can replace the presets without code changes elsewhere.

---

## 7. Relationship to the existing NautIQ CP tab

Nothing in NautIQ is modified. The intended end-state comparison:

| | Current CP tab | This model |
|---|---|---|
| Consumption at median AIS speed | least-cost **CP** consumption (commercial claim) anchored to a generic quadratic | independent prediction from physics + 1,000-vessel corpus |
| Vessel individuality | none | AIS-inferred performance factor |
| Aux/boiler | smeared into the quadratic | separate models |
| Weather | none | route-distribution expectation |
| Uncertainty | none | P50/P75/P90 |

Once validated, the CP table's role flips from *source of truth* to
*claim to be audited*: `gap = predicted − warranted` becomes the pre-fixture
screening signal (the Predict tab already computes this if you paste the CP
pairs).

---

## 8. Known limitations (read before trusting numbers)

1. The physics prior's absolute level depends on the CSR/sea-margin
   assumptions; the residual layer corrects the *fleet-systematic* part of
   that error but a bias shared by your entire noon corpus (e.g. flowmeter
   conventions) will be inherited.
2. Leg-averaged weather under-represents short storms (nonlinear response);
   the quantile bands absorb part of this.
3. The performance factor assumes near-CSR steaming in good weather —
   eco-steaming candidates will look artificially "slow/fouled". Cross-check
   the speed ratio against the trade before believing a large factor.
4. Training data is your managed fleet; a market vessel type outside that
   envelope (e.g. an ore carrier if you have none) gets mostly the physics
   prior with weak correction.
5. Demo data is synthetic and only proves the pipeline recovers built-in
   effects — all performance claims must be re-established on your real corpus.

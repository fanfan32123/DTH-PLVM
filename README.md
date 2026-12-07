# DTH-PLVM

**Dual-Timescale Hamiltonian-Consistent Probabilistic Latent Variable Model for Industrial Soft Sensing**

PyTorch implementation and experiment code for one-step (H = 1) quality-variable prediction
(inferential soft sensing) on multi-condition industrial processes.

DTH-PLVM extends the optimal-control nonlinear dynamical PLVM (**OC-NDPLVM**) of
Chen *et al.*, *IEEE Transactions on Industrial Informatics*, 2024 (DOI
`10.1109/TII.2024.3435466`) with three coupled mechanisms, and reduces **strictly** to that
backbone when all three are switched off, which is what makes the ablations fair.

> Naming map — the same model appears under three labels in this repository:
> `DTH-PLVM` (paper) = `TwoTimeScaleOCNDPLVM` (class, `src/model.py`) =
> `tts_oc_ndplvm` (CLI `--model` value) = `TS-OC-NDPLVM` / `TS-HC-OC-NDPLVM` (older internal notes).

## Contents

| Path | What it is |
|---|---|
| `src/model.py` | DTH-PLVM (`TwoTimeScaleOCNDPLVM`), the anchored backbone (`LegacyOCNDPLVM`), `ModelFlags`, and every mechanism |
| `src/trainer.py` | Condition-balanced chronological TBPTT loop, precision-weighted posterior fusion, offline test-time evaluation, metric aggregation |
| `src/plvm_baselines.py` | Independent reimplementations of NDPLVM, DPLVM, NPLVR, PDTM, DBPSFA, DMVAER |
| `src/baselines.py` | Supplementary GRU/LSTM/MLP/TCN/Transformer heads (not paper-facing) |
| `src/data.py` | Per-condition chronological loading, train-only scaling, window construction, balanced sampler |
| `src/metrics.py` | RMSE / MAE / MAPE / R² / SEP / Bias and the condition-level SEM |
| `experiments/` | Entry points: single run, matrix and suite runners, dataset preparation, mechanism integrity checks |
| `configs/` | Experiment matrices (`dataset, H, condition, suite, model, variant, seed, display_name`) and the default hyperparameter file |
| `scripts/` | One-line launchers for each matrix, multi-GPU sharding, smoke and integrity checks |
| `legacy/`, `reference_original/` | Byte-identical immutable copies of the uploaded OC-NDPLVM reproduction code (see `ORIGINAL_CODE_SHA256.txt`) |
| `data/` | **Dataset descriptions only** (`dataset_info.json` per dataset). Neither the CSVs nor the realized split manifests are redistributed — see [Datasets](#datasets) |
| `docs/BASELINE_IMPLEMENTATION_NOTES.md` | Per-baseline modelling ideas, DOIs, and the reproduction caveat |

## Method

Notation: at sampling index `t`, `u_t ∈ R^{d_u}` are process covariates, `z_t ∈ R^{d_z}` the fast
latent state, `c_t ∈ R^{d_c}` the persistent slow state, `y_t` the measured quality variable and
`ŷ_t` its prediction. Superscripts `base / pri / ctrl / post` label the recurrent prior,
moment-conditioned prior, controlled proposal and fused posterior.

The covariate encoder is a GRU (`src/model.py`), the fast transition is one Planar flow per latent
coordinate (`PlanarFlow`, `TransitionModel`) plus a control head, both retained verbatim from the
OC-NDPLVM backbone. The prediction task is fixed to **H = 1 with known conditions**: every regime's
CSV is loaded, the target at time `t` is predicted from `u_{t-h+1:t}` and `y_{t-h:t-1}`, and `y_t`
is never available at inference.

### 1. Persistent slow-state conditioning (`use_slow`)

A low-frequency process baseline `ū_t = (1-ρ)ū_{t-1} + ρu_t` drives a **bounded mean-reverting SDE**
that persists across windows (`_slow_step`):

```
α_t   = α_max·σ(α_raw) + ε
f_t   = F_max·tanh(W_u·φ(c_{t-1}))
c_t   = C_max·tanh( (c_{t-1} + Δt·ε_s·(-α ⊙ c_{t-1} + f_t)) / C_max )
```

Two auxiliary diagonal variances are propagated alongside the mean: a continuous one
(`v_cont`, linear propagation factor `a = 1 - Δt·ε_s·α`) and the jump one below; both are clipped to
`[0, 10^6]`. The slow state modulates the fast prior through a **gain/bias FiLM path plus a
drift-selective scalar gate** (`_slow_modulate`):

```
[γ, β] = W_m·φ(c_t) + b_m ,  γ = 1 + s_γ·tanh(r_γ) ,  β = s_β·tanh(r_β)
Δμ_raw = (γ - 1) ⊙ μ_base + β
Δμ     = B_s·tanh(Δμ_raw / B_s)                         # elementwise correction budget
ds_t   = ‖-α ⊙ c_t + f_t‖₂ / √(Δt·ε_s·d_c)              # normalized slow-drift score
gs_t   = σ(G_η([φ(c_t); log(1 + ds_t)]))                # slow-drift gate
μ_pri  = μ_base + gs_t·Δμ
```

`W_m` is initialised to **exactly zero** and the gate bias to `-2.5`, so switching the slow branch
on starts as a no-op and can only be selected by the data. `φ(c) = tanh(c/s_c)`.

### 2. Compensated jump-moment modelling (`use_jump`)

Abrupt condition switches are represented through **conditional second moments, not sampled jump
events**. Intensity is driven by the preceding slow state and the current covariate innovation
`δu_t = u_t - ū_{t-1}`:

```
λ_t = λ_max·σ(W_λ·[φ(c_{t-1}); δu_t] + b_λ)
E[Δc_J] = 0 ,   Var(Δc_J) = λ_t·s_J²·Δt ,   s_J = softplus(ℓ_J) + ε
v_jump_t = a² ⊙ v_jump_{t-1} + λ_t·s_J²·Δt
```

Because the jump is *compensated* (zero first moment), no arbitrary mean bias is injected. Both
slow and jump variances load onto the fast prior through one shared matrix `M ∈ R^{d_z×d_c}`:

```
v_pri = v_base + s_v·(M ⊙ M)·v_cont + (M ⊙ M)·v_jump
```

Note the asymmetry: the continuous slow variance is scaled by `s_v`, the jump variance is **not**.

### 3. Moment-aware quadratic quality prediction

The observation map is quadratic with a bounded curvature vector, so the *exact* Gaussian first
moment is available in closed form and variance changes reach the point prediction:

```
g_θ(z) = W_y·z + b_y + ½ Σ_i κ_i·z_i² ,      κ = κ_max·tanh(κ_raw)
ŷ_t    = E[g_θ(z)] = W_y·μ_pri + b_y + ½ Σ_i κ_i·((μ_pri)_i² + v_pri_i)
```

This is a shared nuisance parameterisation rather than a fourth contribution: it is the mechanism
by which the zero-mean jump variance can still influence `ŷ`. The `LegacyOCNDPLVM` head stays
strictly linear.

### 4. Hamiltonian-consistent control (`use_hamiltonian`)

A strictly convex, context-dependent quadratic value function is built so that its state Hessian is
positive definite by construction:

```
V_ω(z, ξ_t) = a_t + q_tᵀz + ½ zᵀPz ,   P = RRᵀ + εI   (R lower-triangular, positive diagonal)
ξ_t = [ỹ_t ; log(1 + v_pri)] ,         ∇_z V_ω = q_t + P·z
H(ν; p_t) = ½‖ν‖² + p_tᵀL·ν ,          L = diag(softplus(ℓ_L) + ε1)
ν* = -Lᵀ·∇_z V_ω(μ_pri, ξ_t)
```

`∇²_ν H = I ≻ 0`, so `ν*` is the **unique** minimiser and `ν* + Lᵀp_t = 0` holds by construction —
the local Hamiltonian stationarity condition is satisfied analytically instead of being approximated
by an unconstrained network, which is exactly the gap this mechanism targets. `ỹ_t` is the observed
`y_t` at historical steps and the model's own `ŷ_t` at the unobserved prediction step; the true
target is never used at target time. `ξ_t` deliberately **excludes** the slow state, so the
`H → Slow + H` comparison changes one mechanism only.

The control then forms a candidate proposal `μ_ctrl = μ_pri + Δt·L·ν*`, whose variance comes from a
control head, and the prior and proposal are merged by **stabilized precision-weighted fusion**:

```
w_pri = v_ctrl/d ,  w_ctrl = v_pri/d ,  d = v_pri + v_ctrl + ε
μ_post = w_pri ⊙ μ_pri + w_ctrl ⊙ μ_ctrl
v_post = (v_pri ⊙ v_ctrl)/d + ε
```

A larger jump-inflated prior variance therefore *automatically* raises the weight of the analytical
control — the three mechanisms are coupled, not stacked.

### 5. Training objective and protocol

```
L = L_pred + L_ctrl + R_jump + R_slow
L_pred = (1/B) Σ_b (ŷ_{b,T} - y_{b,T})²
L_ctrl = (1/2BT) Σ Σ_j ‖ν*_j‖²                    # j starts at 2 (recurrent implementation)
R_jump = (η_J / B·T) Σ λ_{max(λ,1e-8)}            # activity sparsity
R_slow = η_s·[max(0, r - τ_s)]²,  r = ‖Δμ_slow‖₂ / (‖μ_base‖₂ + ε)
```

Only two auxiliary terms exist, and both are weak (`η_J = 2e-4`, `η_s = 5e-4`, `τ_s = 0.05`).
`L_pred` is a plain MSE — the model is trained jointly end-to-end; the original OC-NDPLVM
parameters are **not** frozen (the architecture is unchanged, the parameters are retrained).

* **Condition-balanced chronological training** (`train_epoch_persistent_slow`): every operating
  condition receives exactly `ceil(n_i / slow_tbptt)` optimizer chunks per epoch, so short regimes
  are not out-trained by long ones (asserted at runtime).
* **TBPTT detaches the graph but never resets the numerical state** — this is what "persistent"
  means; the slow state is genuinely continuous across segment boundaries.
* **Warm-up at test time uses process variables only**: the slow state is warmed by
  `train + val` covariates, and no validation *target* is touched.
* **No parameter update on the test split** for any method (DTH-PLVM or baseline). Test-time
  inference is frozen/offline; `protocol.json` records `online_parameter_update: False`.

### Hyperparameters

Defaults (`configs/default_config.txt`), shared by all reported results:

| Group | Setting |
|---|---|
| Structure | `z_dim = 8`, `c_dim = 4`, `history = 8`, `H = 1`, `rnn_dim = 32`, `rnn_layers = 2`, `control_dim = 8`, `hidden = 32` |
| Optimizer | Adam, four groups: `lr_fast 1e-3`, `lr_slow 2e-4`, `lr_jump 5e-4`, `lr_value 1e-3`; grad-clip `5.0`; `batch_size 128` |
| Budgets / bounds | `slow_state_bound 3.0`, `slow_forcing_max 0.15`, `slow_feature_scale 1.50`, `slow_alpha_max 0.20`, `slow_gamma_scale 0.05`, `slow_beta_scale 0.05`, `moment_loading_init 0.50`, `jump_log_scale_init -2.0` |
| Gate init | `slow_gate_bias_init -2.50`, `jump_intensity_bias_init -2.5` |
| Training | `epochs 40`, `patience 8`, `slow_tbptt 128` |

## Datasets

Four datasets from **different units of one chemical plant**. They are proprietary plant data and are
**not included** in this repository, and neither are the derived split manifests — `data/` here carries
only the per-dataset `dataset_info.json` descriptions (columns, shapes, target rule, split strategy).

`experiments/prepare_teacher_datasets.py` regenerates the CSVs and the manifests from the original
plant archives; the split rule it implements is described in [Datasets](#datasets) below and in each
`dataset_info.json`.

| Code | Unit | Process inputs | Quality target (last CSV column) | Regimes | Rows |
|---|---|---|---|---|---|
| `CO2ABS` | CO2 absorption column | 11 | `quality_last_column` | 1 (`state1`) | 30,000 |
| `CO2COMP` | CO2 four-stage compression (O₂ content) | 13 | `AI3012` | 4 (`state1`–`state4`) | 617,526 |
| `HLT4` | High-low temperature shift converter | 26 | `residual_CO_quality` | 4 (`mode1`–`mode4`) | 2,535 |
| `REFORMER` | Primary reformer (一段炉) | 13 | `AR03001.PV` | 1 (`state1`) | 14,000 |

**`HLT4` here is the dataset the manuscript labels `HLT`.** Older notes in the package also mention
`HLT` / `PD` — those are the *superseded* earlier datasets, are not shipped, and are rejected by
`--dataset`.

Required layout (`src/data.py` globs `*.csv` per split, so the file stem *is* the regime name):

```
data/<DATASET>/dataset_info.json
data/<DATASET>/train/<regime>.csv
data/<DATASET>/val/<regime>.csv
data/<DATASET>/test/<regime>.csv
```

Loader contract, enforced with a `ValueError` if violated: the **last column is the quality variable
and every preceding column is a process feature**; the header of the first train file is authoritative
and must match across train/val/test in order; the regime name sets must be identical across splits.

**Regime-balanced chronological split.** Each regime is split chronologically (60/20/20 by default),
never shuffled, and no window crosses a regime or split boundary. A process-only jump score
`s = ‖x_t - EMA_{t-1}(x)‖₂ / √d_x` (`ema_rate = 0.05`, computed on train-standardised covariates)
defines a **train-prefix q95 threshold**; a split boundary is moved to the nearest legal boundary only
if a segment would otherwise contain no q95 jump episode, and never cuts inside one. Outcome:
CO2ABS, REFORMER, all four CO2COMP regimes and HLT4/`mode2` keep the original 60/20/20; HLT4
`mode1`/`mode3`/`mode4` are boundary-adjusted (`mode1` → 51.3/28.7/20.0) so every split contains at
least one jump episode. **No quality variable is used to build or select a split.** Scalers are
fitted on the train split only, pooled across regimes.

## Evaluation protocol

`src/metrics.py` computes all metrics in **original target units** (predictions are inverse-scaled
first):

| Metric | Definition |
|---|---|
| RMSE | `√mean(e²)` |
| MAE | `mean(|e|)` |
| MAPE | `mean(|e| / denom)·100`, `denom = |y|` if `|y| > 1e-8` else `mean(|y|) + 1e-8` (guarded, not textbook) |
| R² | `1 - ss_res/(ss_tot + 1e-12)` |
| SEP | `√(Σ(e - bias)²/(n-1))` — standard error of prediction, dispersion of *centred* residuals |
| Bias, BiasSE | mean residual; `SEP/√n` |

Two aggregation levels are reported per run and the distinction matters:

* **Macro** (`macro_*`) — arithmetic mean over regimes with equal weight, plus a regime-level SEM.
  **Every headline RMSE/MAE/SEP in this repository and in the paper is macro.**
* **Pooled** (`pooled_r2`) — R² computed once over all concatenated test samples. The paper reports
  pooled R²; there is no separate Q² quantity.

A single seed's `_se` columns are *regime*-level SEM, so for the single-regime datasets (CO2ABS,
REFORMER) they collapse to `0.0` and carry no uncertainty information — seed uncertainty comes from
the five-seed aggregation instead.

**Seeds and statistics.** Benchmark and ablation tables use **five seeds (1024, 2048, 4096, 8192,
16384)** and report *mean ± SEM of the mean* (`std(ddof=1)/√5`) across the five per-seed
`metrics.csv` files. Seeds change initialisation and chronological chunk ordering only — the data
split is fixed.

**Regime-stratified ("specialized") analysis.** The manuscript's Figures 4–6 stratify the *frozen*
per-run predictions by process-only regimes rather than retraining: a slow-drift score
`‖EMA_t(x) - EMA_{t-L}(x)‖₂/√d_x` gives `low/medium/high_drift` bins and a jump score
`‖x_t - EMA_{t-1}(x)‖₂/√d_x` gives `normal/transition/abrupt` bins. Thresholds come from train-only
scores and **quality is never used to define a subset**, which is what keeps the stratification
honest. Paired RMSE gains are `100·(RMSE_ref - RMSE_cand)/RMSE_ref` for the six principled
comparisons (`base→slow_only`, `hamiltonian_only→no_jump`, `no_slow→full` for the slow pathway;
`base→jump_only`, `hamiltonian_only→no_slow`, `no_jump→full` for the jump pathway), alongside
mechanism-activation diagnostics (mean λ ratio abrupt/normal, Spearman(λ, jump score),
`slow_to_base_ratio` high/low drift, lag-1 autocorrelation of the slow mean). All of these inputs are
already written per run into `predictions.csv`, so the stratification can be rebuilt from them. These
are *mechanism* evidence and deliberately do not replace overall
RMSE.

## Ablation switches

`--variant` selects a mechanism combination (mapping in `experiments/run_experiment.py`):

| `--variant` | Slow | Jump | Hamiltonian | Role |
|---|:-:|:-:|:-:|---|
| `base_reproduction` | – | – | – | Matched in-model baseline (same backbone/protocol, no new mechanism) |
| `slow_only` | ✓ | – | – | S |
| `jump_only` | – | ✓ | – | J |
| `hamiltonian_only` | – | – | ✓ | **H** |
| `slow_jump` | ✓ | ✓ | – | **S+J** |
| `no_hamiltonian` | ✓ | ✓ | – | S+J (duplicate of `slow_jump`, kept for subtraction-style tables) |
| `no_slow` | – | ✓ | ✓ | **J+H** |
| `no_jump` | ✓ | – | ✓ | **S+H** |
| `full` | ✓ | ✓ | ✓ | **Full = DTH-PLVM** |
| `full_no_slow_gate` | ✓ | ✓ | ✓ | Gate forced to 1 — tests the drift-selective gate |
| `full_no_moment` | ✓ | ✓ | ✓ | Plug-in decoder `g(E[z])`, drops the covariance term |
| `full_no_jump_innovation` | ✓ | ✓ | ✓ | Intensity sees `0` instead of `x - ū` |
| `full_no_jump_sparsity` | ✓ | ✓ | ✓ | Drops the jump-sparsity regulariser |

Do not treat `slow_jump` and `no_hamiltonian` as two different algorithms when aggregating.
The last four rows are internal-mechanism ablations; `configs/ablation_matrix_complete.csv` runs all
13 variants for both `tts_oc_ndplvm` and `legacy_oc_ndplvm` on every dataset.

## Results

Every number below is taken from the manuscript
(*Dual-Timescale Hamiltonian Consistency Probabilistic Latent Variable Model for Industrial Soft
Sensing*, IEEE TII draft), not from an archived run: this repository ships no `result/` directory and
no table-assembly scripts. The code here is what produces the inputs — see
[What the runners produce](#what-the-runners-produce) — and the datasets themselves are not
redistributable, so the tables cannot be regenerated from this repository alone.

### Comparison with existing methods

Five seeds, mean ± SEM, same protocol for every method. **Table I** of the manuscript.
RMSE / MAE / SEP for CO2ABS, CO2COMP and HLT are in `1e-3`; REFORMER is in its original target scale.
Best mean per dataset and metric in **bold**.

#### CO2ABS

| Model | Macro RMSE ↓ | Macro MAE ↓ | Macro SEP ↓ | Pooled R² ↑ |
|---|---|---|---|---|
| OC-NDPLVM | 2.696 ± 0.342 | 2.125 ± 0.225 | 2.357 ± 0.231 | 0.4397 ± 0.1521 |
| NDPLVM | 7.427 ± 0.650 | 6.395 ± 0.664 | 5.509 ± 0.651 | −3.1193 ± 0.6876 |
| DPLVM | 12.346 ± 1.915 | 11.111 ± 1.626 | 7.164 ± 1.703 | −11.1061 ± 3.6377 |
| NPLVR | 15.557 ± 2.329 | 13.532 ± 2.243 | 11.754 ± 1.715 | −18.1063 ± 6.0924 |
| PDTM | 7.813 ± 0.619 | 6.741 ± 0.588 | 5.845 ± 0.621 | −3.5336 ± 0.7047 |
| DBPSFA | 15.703 ± 1.285 | 13.676 ± 1.156 | 12.259 ± 1.405 | −17.3448 ± 3.0064 |
| DMVAER | 7.905 ± 0.668 | 6.798 ± 0.652 | 6.188 ± 0.453 | −3.6571 ± 0.7431 |
| **DTH-PLVM** | **1.165 ± 0.372** | **1.004 ± 0.373** | **0.708 ± 0.051** | **0.8615 ± 0.0894** |

#### CO2COMP

| Model | Macro RMSE ↓ | Macro MAE ↓ | Macro SEP ↓ | Pooled R² ↑ |
|---|---|---|---|---|
| OC-NDPLVM | 3.328 ± 0.050 | 2.613 ± 0.044 | 3.234 ± 0.033 | 0.9465 ± 0.0014 |
| NDPLVM | 7.677 ± 0.193 | 6.263 ± 0.189 | 5.880 ± 0.103 | 0.7248 ± 0.0133 |
| DPLVM | 11.692 ± 0.053 | 9.895 ± 0.048 | 7.824 ± 0.024 | 0.3588 ± 0.0060 |
| NPLVR | 7.616 ± 0.161 | 6.254 ± 0.163 | 5.979 ± 0.099 | 0.7241 ± 0.0113 |
| PDTM | 7.256 ± 0.352 | 5.877 ± 0.319 | 5.834 ± 0.169 | 0.7466 ± 0.0310 |
| DBPSFA | 8.091 ± 0.365 | 6.600 ± 0.276 | 6.273 ± 0.278 | 0.6859 ± 0.0251 |
| DMVAER | 7.390 ± 0.242 | 6.102 ± 0.218 | 5.543 ± 0.112 | 0.7449 ± 0.0163 |
| **DTH-PLVM** | **3.178 ± 0.012** | **2.489 ± 0.010** | **3.130 ± 0.014** | **0.9497 ± 0.0005** |

#### HLT (`HLT4`)

| Model | Macro RMSE ↓ | Macro MAE ↓ | Macro SEP ↓ | Pooled R² ↑ |
|---|---|---|---|---|
| OC-NDPLVM | 16.308 ± 0.943 | 12.601 ± 0.888 | 14.245 ± 0.473 | 0.8765 ± 0.0146 |
| NDPLVM | 19.038 ± 1.224 | 15.621 ± 1.130 | 13.396 ± 0.766 | 0.8271 ± 0.0220 |
| DPLVM | 18.672 ± 0.099 | 14.688 ± 0.091 | 18.182 ± 0.072 | 0.8405 ± 0.0017 |
| NPLVR | 19.179 ± 0.667 | 15.137 ± 0.581 | 15.800 ± 0.270 | 0.8298 ± 0.0118 |
| PDTM | 17.740 ± 0.842 | 13.835 ± 0.779 | 14.880 ± 0.463 | 0.8523 ± 0.0144 |
| DBPSFA | 19.786 ± 0.455 | 15.738 ± 0.409 | 16.553 ± 0.393 | 0.8193 ± 0.0083 |
| DMVAER | 17.133 ± 1.268 | 13.900 ± 1.334 | 12.618 ± 0.694 | 0.8575 ± 0.0225 |
| **DTH-PLVM** | **12.560 ± 0.714** | **8.958 ± 0.545** | **11.565 ± 0.709** | **0.9220 ± 0.0087** |

#### REFORMER

| Model | Macro RMSE ↓ | Macro MAE ↓ | Macro SEP ↓ | Pooled R² ↑ |
|---|---|---|---|---|
| OC-NDPLVM | 1.7797 ± 0.3704 | 1.5275 ± 0.3515 | 0.9538 ± 0.1281 | −1.6535 ± 0.9868 |
| NDPLVM | 4.2266 ± 0.1804 | 4.0216 ± 0.1794 | 1.2987 ± 0.0489 | −11.8487 ± 1.1056 |
| DPLVM | 3.2051 ± 0.1830 | 2.9475 ± 0.1940 | 1.2533 ± 0.0136 | −6.4306 ± 0.8067 |
| NPLVR | 3.3447 ± 0.0909 | 3.0881 ± 0.0975 | 1.2832 ± 0.0115 | −7.0116 ± 0.4362 |
| PDTM | 3.8980 ± 0.1326 | 3.6853 ± 0.1433 | 1.2650 ± 0.0182 | −9.8992 ± 0.7451 |
| DBPSFA | 3.5845 ± 0.0694 | 3.3420 ± 0.0781 | 1.2947 ± 0.0252 | −8.1879 ± 0.3626 |
| DMVAER | 4.4333 ± 0.0644 | 4.2474 ± 0.0648 | 1.2703 ± 0.0106 | −13.0453 ± 0.4108 |
| **DTH-PLVM** | **0.6266 ± 0.0042** | **0.4158 ± 0.0061** | **0.6248 ± 0.0040** | **0.7196 ± 0.0037** |

DTH-PLVM gives the lowest mean macro RMSE on all four datasets, with the clearest separation on
CO2ABS and REFORMER; on REFORMER it also flips pooled R² from negative for every external baseline
to positive. The large baseline errors on CO2ABS and REFORMER should be read as a
model–process-suitability statement, not as a claim that those architectures are ineffective in
general: CO2COMP and HLT, whose targets are better predicted, are exactly where the baselines hold
up. A negative pooled R² only means the predictor loses to the constant-mean reference on that test
set.

### Ablation study

Five core configurations, same protocol. **Table II** of the manuscript. Units as above
(`1e-3` for the first three datasets). **S** = slow-state conditioning, **J** = jump-variance
modelling, **H** = Hamiltonian control, **Full** = S + J + H = DTH-PLVM.

| Dataset | Configuration | Macro RMSE ↓ | Macro MAE ↓ | Macro SEP ↓ | Pooled R² ↑ |
|---|---|---|---|---|---|
| CO2ABS | H | 1.205 ± 0.266 | 1.030 ± 0.264 | 0.742 ± 0.043 | 0.8744 ± 0.0584 |
| | S+H | 0.868 ± 0.096 | 0.679 ± 0.093 | 0.756 ± 0.070 | 0.9427 ± 0.0118 |
| | J+H | **0.734 ± 0.032** | **0.573 ± 0.029** | **0.660 ± 0.037** | **0.9607 ± 0.0034** |
| | S+J | 4.608 ± 0.657 | 4.067 ± 0.680 | 2.513 ± 0.136 | −0.6636 ± 0.3981 |
| | Full | 1.165 ± 0.372 | 1.004 ± 0.373 | 0.708 ± 0.051 | 0.8615 ± 0.0894 |
| CO2COMP | H | 3.214 ± 0.023 | 2.502 ± 0.013 | 3.157 ± 0.030 | 0.9487 ± 0.0008 |
| | S+H | 3.186 ± 0.025 | 2.497 ± 0.020 | 3.135 ± 0.015 | 0.9497 ± 0.0008 |
| | J+H | **3.173 ± 0.024** | **2.486 ± 0.019** | **3.125 ± 0.014** | **0.9501 ± 0.0009** |
| | S+J | 3.392 ± 0.056 | 2.633 ± 0.030 | 3.304 ± 0.055 | 0.9444 ± 0.0015 |
| | Full | 3.178 ± 0.012 | **2.489 ± 0.010** | 3.130 ± 0.014 | 0.9497 ± 0.0006 |
| HLT | H | 12.980 ± 0.680 | 9.510 ± 0.527 | 11.512 ± 0.688 | 0.9186 ± 0.0095 |
| | S+H | **11.861 ± 0.571** | **8.777 ± 0.384** | **10.540 ± 0.600** | **0.9327 ± 0.0075** |
| | J+H | 12.414 ± 0.423 | 8.982 ± 0.296 | 11.116 ± 0.565 | 0.9246 ± 0.0059 |
| | S+J | 21.393 ± 2.555 | 17.334 ± 2.214 | 18.828 ± 1.928 | 0.7759 ± 0.0530 |
| | Full | 12.560 ± 0.714 | 8.958 ± 0.545 | 11.565 ± 0.709 | 0.9220 ± 0.0087 |
| REFORMER | H | 0.6400 ± 0.0054 | 0.4313 ± 0.0051 | 0.6351 ± 0.0048 | 0.7075 ± 0.0050 |
| | S+H | 0.6280 ± 0.0040 | 0.4246 ± 0.0055 | 0.6243 ± 0.0039 | 0.7184 ± 0.0035 |
| | J+H | 0.6283 ± 0.0049 | **0.4144 ± 0.0038** | **0.6233 ± 0.0035** | 0.7181 ± 0.0044 |
| | S+J | 1.6261 ± 0.2431 | 1.3466 ± 0.2093 | 1.0238 ± 0.1159 | −1.0569 ± 0.5382 |
| | Full | **0.6266 ± 0.0042** | 0.4158 ± 0.0061 | 0.6248 ± 0.0040 | **0.7196 ± 0.0037** |

Findings, as they hold in these tables:

* **The benefit of S and J is process-dependent.** CO2ABS is best with J+H, HLT with S+H, and
  CO2COMP only gains marginally on top of an already-accurate H-only predictor.
* **Removing H is the one consistent failure mode.** S+J (no control) degrades RMSE on all four
  datasets — badly so on CO2ABS and HLT — which is the controlled evidence for the analytical
  posterior correction.
* **Effects are non-additive**; combining S with the best J+H on CO2ABS *worsens* that dataset's
  best reduced configuration, and adding J to S+H does not help HLT. Mean- and variance-conditioning
  have to be balanced per process, and `Full` need not dominate every reduced model.
* Since the compensated jump has no direct mean increment, its gain in point prediction is
  attributable to the quadratic observation map: added latent variance changes the expected quality
  through learned (possibly negative) curvature coefficients.

### Paired gains and error structure

Conditional macro-RMSE reductions for the three additions — `+H` (S+J → Full), `+Slow` (H → S+H),
`+Jump` (H → J+H) — computed from the means above (Figures 4–5):

| Addition | CO2ABS | CO2COMP | HLT | REFORMER |
|---|---|---|---|---|
| +H (S+J → Full) | 74.7 % reduction | 6.3 % reduction | 41.3 % reduction | 61.5 % reduction |
| +Slow (H → S+H) | 28.0 % reduction | 0.87 % reduction | 8.6 % reduction | 1.9 % reduction |
| +Jump (H → J+H) | 39.1 % reduction | 1.3 % reduction | 4.4 % reduction | 1.8 % reduction |

(Percentages here are computed from the Table II mean values above — `100·(RMSE_ref − RMSE_cand)/RMSE_ref`
— not read off the figure. `+H` on CO2ABS is 4.608 → 1.165. The large `+H` gains on CO2ABS and
REFORMER partly reflect the weak S+J starting configuration; the largest `+Slow` and `+Jump` effects
occur on HLT and CO2ABS.)

Separating *what kind* of error is reduced (Figure 6): J+H improves RMSE and MAE on CO2ABS far more
than SEP, and S+H does the same on HLT. Because SEP measures centred-residual dispersion while RMSE
and MAE also carry persistent offsets, this pattern indicates corrections to the **level/magnitude**
of the prediction error rather than mere suppression of residual variability.

### Internal-state trace (REFORMER, `Full`, seed 1024, target `t = 1140`)

**Table III** of the manuscript — variances averaged over the 8 latent coordinates, predictions in
the original quality scale, all stages evaluated with **fixed** Full-model weights and history (not
separately retrained models). `t = 1140` is where the abruptness score exceeds the 95th-percentile
threshold.

| Prior-moment quantity | Value | Stepwise prediction | Value |
|---|---|---|---|
| Slow mean shift norm | 0.000471 | Base-prior prediction | 5.449216 |
| Base mean prior variance | 1.279461 | + Slow mean | 5.450049 |
| Slow added mean variance | 0.003646 | + Slow variance | 5.450028 |
| Jump added mean variance | 0.027715 | + Jump variance | 5.449869 |
| Final mean prior variance | 1.310821 | Observed quality | 4.860148 |
| Last posterior shift norm | 0.607902 | Final absolute error | 0.589720 |

The jump contribution to mean diagonal latent variance is ≈ **7.6×** the continuous-slow contribution
(0.027715 / 0.003646) at this abrupt target, yet the *signed* increments fed to the decoder are
positive for slow-mean and **negative** for slow-variance and jump-variance. That sign pattern is a
direct consequence of the second-moment-aware decoder: non-negative variance increments multiplied by
curvature coefficients that may be negative. The net adjustment here (≈ +0.0007 against an absolute
error of 0.5897) is small, so this trace verifies the **pathways** through which each component
enters the point estimate — it is not a per-sample accuracy proof. Together with the algebraic
stationarity of `ν*`, it gives a mechanism-level explanation of the dataset-level ablations.

### Sensitivity and robustness

One-at-a-time perturbation of eight hyperparameters (Figure 9, **Table V**), mean paired-seed
percentage change in macro RMSE versus each dataset's own default, on all four datasets.

| Mechanism | Hyperparameter | Lower | Default | Higher |
|---|---|---|---|---|
| Slow | time-scale factor `ε_s` | 0.05 | **0.10** | 0.20 |
| | EMA rate `ρ` | 0.005 | **0.010** | 0.020 |
| | slow mean bound `B_s` | 0.05 | **0.10** | 0.20 |
| | continuous-variance scale `s_v` | 0.125 | **0.250** | 0.500 |
| Jump | intensity cap `λ_max` | 0.10 | **0.20** | 0.40 |
| | sparsity weight `η_J` | 1e-4 | **2e-4** | 4e-4 |
| Hamiltonian | diffusion init scale (`ℓ_L` via `softplus⁻¹(1.35)`, `src/model.py`) | 0.675 | **1.35** | 2.70 |
| | value-network learning rate | 5e-4 | **1e-3** | 2e-3 |

Representative paired changes at the **H diffusion initialization scale** (Table IV; each percentage
is computed per seed against that dataset's own default, then averaged):

| Dataset | Default macro RMSE | Perturbation | Paired RMSE change |
|---|---|---|---|
| CO2ABS | 1.165 ± 0.372 (×1e-3) | `1.35 → 0.675` | **+330.26 ± 158.47 %** |
| CO2COMP † | 3.364 ± 0.051 (×1e-3) | `1.35 → 0.675` | −1.45 ± 1.13 % |
| HLT | 3.931 ± 1.103 (×1e-3) | `1.35 → 0.675` | **+473.91 ± 251.40 %** |
| REFORMER | 0.6266 ± 0.0042 | `1.35 → 0.675` | +14.63 ± 5.44 % |
| REFORMER | 0.6266 ± 0.0042 | `1.35 → 2.700` | +2.18 ± 0.76 % |
| REFORMER | 0.6266 ± 0.0042 | value LR `1e-3 → 2e-3` | +5.05 ± 1.80 % |

† CO2COMP uses at most 80,000 training windows per regime, so its default is **not** directly
comparable with the full-window Table I value of 3.178.

The dominant, and strongly **asymmetric**, effect is the H-diffusion initialization: halving it
explodes RMSE on CO2ABS and HLT while increasing it is mild, because `L` scales the analytical
control in both the control law and the proposal mean — too small an `L` weakens the correction and
its interaction with the recurrent prior. Raising the jump-intensity cap on HLT *increases* error,
agreeing with the ablation evidence that stronger jump conditioning is not automatically beneficial
when slow conditioning already works. Practical reading: keep the backbone, and select pathway
strengths from the observed operating characteristics — diffusion initialization and pathway
strength are the first things to check when transferring to a new process.

## Running experiments

### Install

```bash
conda create -n dth python=3.11 -y && conda activate dth
pip install -r requirements.txt        # plus a torch build for your CUDA/CPU setup
```

Requires **PyTorch** (`import torch` throughout `src/`; the released `requirements.txt` omits it — it
has been added here). `scipy` is only needed by `experiments/prepare_teacher_datasets.py`, which
rebuilds the CSVs from the original MAT archives and therefore needs the raw archives. Everything
else is CPU-or-GPU pure PyTorch.

### Single run

```bash
python experiments/run_experiment.py --dataset REFORMER --model tts_oc_ndplvm \
  --variant full --seed 2048 --device cuda:0 --epochs 40
```

Each run writes `result/<DATASET>_H1_KNOWN_<model>_<variant>_s<seed>/` (see
[What the runners produce](#what-the-runners-produce)); **`protocol.json`** in it is the authoritative
record of the protocol actually used for that run. A completed run is skipped unless `--overwrite`.

Quick CPU sanity check (seconds, no data changes needed):

```bash
python experiments/run_experiment.py --dataset HLT4 --model tts_oc_ndplvm --variant full \
  --device cpu --epochs 1 --patience 1 --slow-tbptt 4 \
  --max-train-windows-per-condition 8 --max-test-points-per-condition 20 \
  --out-root ./result_smoke --overwrite
```

### Matrices and multi-GPU

```bash
python experiments/run_matrix.py --matrix configs/fair_core_matrix.csv --gpus 0,1,2,3,4,5 --epochs 40
bash scripts/run_fair_core_6gpu.sh --force           # verify + matrix + every aggregation step
bash scripts/run_regime_balanced_recheck_6gpu.sh     # all 4 datasets, 30 epochs
bash scripts/run_paper_core_multiseed_6gpu.sh        # 4 datasets × 6 configs × 5 seeds
bash RUN_NEW_DATA.sh core|all|comparisons|multiseed  # top-level convenience dispatch
```

The `6gpu` scripts are one *thread per device id* (no DDP, no process pool); each child is launched
with `CUDA_VISIBLE_DEVICES=<id>` **and** `--device cuda:0`, so any number of devices works:
`GPUS=0,1 bash scripts/run_fair_core_6gpu.sh --force`, `EPOCHS=20 GPUS=0 bash …`. `OMP_NUM_THREADS`
defaults to 4 per job. The five-seed core matrices are `configs/paper_core_multiseed_matrix.csv`
(= `multiseed_core_matrix.csv` = `new_teacher_multiseed_matrix.csv`, byte-identical). Per-run output
directories are keyed by `(dataset, model, variant, seed)`, so parallel jobs never collide. Jobs are
resumable: an existing `metrics.csv` is skipped unless `--force`.

### What the runners produce

This release ships the model, the training/evaluation path and the experiment runners; the scripts
that assemble the paper's result tables are **not** included. Each run leaves everything needed to
assemble them in its own directory:

```
result/<DATASET>_H1_KNOWN_<model>_<variant>_s<seed>/
├── metrics.csv                 # macro_* and pooled_* for all six metrics + params/seconds
├── per_condition_metrics.csv   # same, before the macro average
├── predictions.csv             # per test target: true/pred/residual + 28 mechanism columns
├── predictions.npz             # the same arrays
├── training_history.csv, model.pt, config.json, summary.json, protocol.json
```

So a comparison table is a group-by over `metrics.csv` — mean and `std(ddof=1)/√n` across the five
seed directories for a `(dataset, model, variant)` triple. The regime-stratified analysis in
[Evaluation protocol](#evaluation-protocol) is a join of `predictions.csv` against train-only
thresholds; no retraining is involved.

### Mechanism self-checks

```bash
python experiments/verify_core_math_consistency.py     # backbone equivalence + protocol invariants
python experiments/verify_original_sources_immutable.py # originals still match their SHA256
python experiments/verify_new_data_package.py           # data/ layout and regime consistency
python experiments/validate_teacher_datasets.py         # dataset_info.json vs CSV shapes
```

`verify_core_math_consistency.py` is the one worth running after any edit: it asserts that with all
three flags off the model is numerically the backbone, that every proposed-model variant uses
chronological persistent training while `LegacyOCNDPLVM` does not, and that the value Hessian is
positive definite.

## Notes and caveats

* **Baselines are reimplementations.** `ndplvm`, `dplvm`, `nplvr`, `pdtm`, `dbpsfa`, `dmvaer` are
  independent PyTorch implementations under a common interface, built to preserve each method's
  defining modelling idea. They are **not** the original authors' official source code; DMVAER was
  additionally cross-checked against the Apache-2.0 InduTS-SS benchmark. Keep that wording if these
  numbers are cited. `docs/BASELINE_IMPLEMENTATION_NOTES.md` has the per-method detail and DOIs.
* **`legacy/` and `reference_original/` are deliberately duplicated**, byte-identical copies of the
  uploaded OC-NDPLVM reproduction code; `verify_original_sources_immutable.py` checks both against
  `ORIGINAL_CODE_SHA256.txt`. Do not edit them — they are the anchor for the fairness claim.
* **`teacher_*` in file and script names refers to the datasets contributed by our advisor**, not to
  teacher–student learning. There is no distillation anywhere in this code.
* **"Hamiltonian" means the local stationarity relation** `ν* = -Lᵀ∇_z V` on a parameterised
  strictly convex quadratic value function — not a symplectic/Poisson structure and not a
  global energy conservation property. The guarantee is for the specified local quadratic control
  subproblem.
* **Known stale entry points** in this snapshot (kept unmodified, listed so you don't trust them):
  `scripts/smoke_test.sh` passes `--dataset HLT`, which the current CLI rejects, so it cannot complete;
  `experiments/verify_final_mechanisms.py` asserts gradients on `moment_curvature_network`, a module
  removed when the closed-form quadratic moment path replaced it; `scripts/verify_data_integrity.sh`
  and `scripts/verify_teacher_data_integrity.sh` reference `DATA_SHA256.txt` /
  `TEACHER_UPLOAD_SHA256.txt`, which are not part of this package.
  `configs/experiment_matrix.csv` and `configs/diagnostic_matrix.csv` predate the four-dataset switch.
  Use the equivalents listed above instead.
* **This repository is the model and the experiment drivers, not the results pipeline.** The
  table-assembly and regime-stratification scripts, and the derived split manifests, have been removed
  from the release; the launchers in `scripts/` were trimmed accordingly and now stop after training.
  Every input those steps consumed is still written per run (`metrics.csv`, `per_condition_metrics.csv`,
  `predictions.csv`), so the analysis is reproducible from the run outputs.
* Several `*_6gpu.sh` names are historical `exec` redirects (`run_multiseed_core_6gpu.sh` actually
  runs `configs/new_teacher_multiseed_matrix.csv`), and `--moment-output-scale`,
  `--moment-curvature-max`, `--moment-correction-max` are accepted and range-checked but no longer
  read by any forward pass. `--beta` and `--history-recon` only affect the non-OC PLVM baselines.
* Datasets come from a partner plant and are not redistributable; the manuscript's numbers cannot be
  regenerated from this repository alone.

## Citation

```bibtex
@article{dth-plvm-2026,
  title   = {Dual-Timescale Hamiltonian Consistency Probabilistic Latent Variable Model
             for Industrial Soft Sensing},
  author  = {Yang, Fan and others},
  journal = {IEEE Transactions on Industrial Informatics},
  year    = {2026},
  note    = {Manuscript under review}
}
```

Backbone being extended:

```bibtex
@article{chen2024ocndplvm,
  author  = {Z. Chen and H. Wang and G. Chen and Y. Ma and L. Yao and Z. Ge and Z. Song},
  title   = {Analyzing and Improving Supervised Nonlinear Dynamical Probabilistic Latent
             Variable Model for Inferential Sensors},
  journal = {IEEE Transactions on Industrial Informatics},
  volume  = {20}, number = {11}, pages = {13296--13307}, year = {2024},
  doi     = {10.1109/TII.2024.3435466}
}
```

<div align="center">

# DTH-PLVM

**Dual-Timescale Hamiltonian-Consistent Probabilistic Latent Variable Model for Industrial Soft Sensing**

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-CPU%20%7C%20CUDA-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![IEEE TII](https://img.shields.io/badge/IEEE%20TII-Manuscript%20Under%20Review-00629B?style=flat-square&logo=ieee&logoColor=white)](#citation)
[![Task](https://img.shields.io/badge/Task-Industrial%20Soft%20Sensing%20(H%3D1)-2EA44F?style=flat-square)](#overview)

[Overview](#overview) · [Method](#method) · [Datasets](#datasets) · [Evaluation](#evaluation-protocol) · [Results](#results) · [Running Experiments](#running-experiments) · [Notes](#notes-and-caveats) · [Citation](#citation)

</div>

---

## Overview

PyTorch implementation and experiment suite for **one-step ($H = 1$) quality-variable prediction (inferential soft sensing)** on multi-condition industrial processes.

**DTH-PLVM** extends the optimal-control nonlinear dynamical probabilistic latent variable model (**OC-NDPLVM**) of Chen *et al.*, *IEEE Transactions on Industrial Informatics*, 2024 (DOI: [`10.1109/TII.2024.3435466`](https://doi.org/10.1109/TII.2024.3435466)) with three tightly coupled mechanisms:

1. **Persistent Slow-State Conditioning (`use_slow`)** — a bounded mean-reverting slow SDE driven by a low-frequency EMA process baseline, coupled to the fast prior through a zero-initialized FiLM modulation path and a drift-selective scalar gate.
2. **Compensated Jump-Moment Modelling (`use_jump`)** — an innovation-driven, zero-mean compensated jump process propagating conditional second moments into the fast prior variance without injecting arbitrary mean bias, coupled to point prediction through a closed-form quadratic moment-aware decoder.
3. **Hamiltonian-Consistent Optimal Control (`use_hamiltonian`)** — a strictly convex quadratic value function guaranteeing analytical local Hamiltonian stationarity ($`\nu^* = -L^\top \nabla_z V_\omega`$), merged with the prior via stabilized precision-weighted posterior fusion.

When all three mechanisms are switched off, the architecture reduces **strictly** to the anchored OC-NDPLVM backbone, ensuring fair and controlled ablations.

> [!NOTE]
> **Naming Map** — The same model appears under several labels across the paper and codebase:
> `DTH-PLVM` (manuscript) $`\equiv`$ `TwoTimeScaleOCNDPLVM` (class in `src/model.py`) $`\equiv`$ `tts_oc_ndplvm` (CLI `--model` flag) $`\equiv`$ `TS-OC-NDPLVM` / `TS-HC-OC-NDPLVM` (earlier internal notes).

### Architecture Flow

```mermaid
flowchart LR
    U["Process Covariates u_t"] --> GRU["GRU Encoder + PlanarFlow Backbone"]
    U --> EMA["Low-Frequency Baseline u_bar_t & Innovation delta_u_t"]

    EMA --> Slow["1. Persistent Slow SDE (c_t, v_cont)"]
    EMA --> Jump["2. Compensated Jump Moment (lambda_t, v_jump)"]
    Slow --> Jump

    GRU --> Base["Base Fast Prior (mu_base, v_base)"]
    Slow -->|"FiLM + Drift-Selective Gate g_s"| Prior["Modulated Fast Prior (mu_pri, v_pri)"]
    Jump -->|"Shared Variance Loading M⊙M"| Prior
    Base --> Prior

    Prior --> Dec["3. Moment-Aware Quadratic Decoder -> y_hat_t"]
    Prior --> Ham["4. Hamiltonian Control (nu* = -L^T grad_z V_w)"]
    Dec -->|"Context xi_t"| Ham

    Prior --> Fusion["Stabilized Precision-Weighted Fusion"]
    Ham -->|"Proposal (mu_ctrl, v_ctrl)"| Fusion
    Fusion --> Post["Posterior State (mu_post, v_post)"]
```

---

## Repository Contents

| Path | Description |
| :--- | :--- |
| `src/model.py` | DTH-PLVM (`TwoTimeScaleOCNDPLVM`), anchored backbone (`LegacyOCNDPLVM`), `ModelFlags`, and all three mechanisms |
| `src/trainer.py` | Condition-balanced chronological TBPTT loop, precision-weighted posterior fusion, offline test-time evaluation, and metric aggregation |
| `src/plvm_baselines.py` | Independent PyTorch reimplementations of `NDPLVM`, `DPLVM`, `NPLVR`, `PDTM`, `DBPSFA`, and `DMVAER` |
| `src/baselines.py` | Supplementary GRU / LSTM / MLP / TCN / Transformer heads (not paper-facing) |
| `src/data.py` | Per-condition chronological loading, train-only scaling, window construction, and condition-balanced sampler |
| `src/metrics.py` | `RMSE`, `MAE`, `MAPE`, `R²`, `SEP`, `Bias`, and condition-level SEM |
| `experiments/` | Entry points: single run, matrix and suite runners, dataset preparation, and mechanism integrity checks |
| `configs/` | Experiment matrices (`dataset, H, condition, suite, model, variant, seed, display_name`) and default hyperparameters |
| `scripts/` | One-line launchers for each matrix, multi-GPU sharding, smoke tests, and integrity verification |
| `legacy/`, `reference_original/` | Byte-identical immutable copies of the uploaded OC-NDPLVM reproduction code (verified by `ORIGINAL_CODE_SHA256.txt`) |
| `data/` | **Dataset metadata only** (`dataset_info.json` per dataset). Raw CSVs and split manifests are not redistributed — see [Datasets](#datasets) |
| `docs/BASELINE_IMPLEMENTATION_NOTES.md` | Per-baseline modelling details, DOIs, and reproduction caveats |

---

## Method

### Notation & Task Setup

At sampling index $t$:

- $`u_t \in \mathbb{R}^{d_u}`$ denotes process covariates, $`z_t \in \mathbb{R}^{d_z}`$ the fast latent state, and $`c_t \in \mathbb{R}^{d_c}`$ the persistent slow latent state.
- $`y_t \in \mathbb{R}`$ is the measured quality variable and $`\widehat{y}_t`$ its point prediction.
- Subscripts/superscripts $`\mathrm{base}`$, $`\mathrm{pri}`$, $`\mathrm{ctrl}`$, and $`\mathrm{post}`$ denote the recurrent base prior, moment-conditioned prior, controlled candidate proposal, and fused posterior, respectively.

The covariate encoder is a multi-layer GRU (`src/model.py`), and the fast state transition uses one Planar Flow per latent coordinate (`PlanarFlow`, `TransitionModel`) alongside a control head — both retained verbatim from the OC-NDPLVM backbone. The task is fixed to **one-step prediction ($H = 1$) with known operating conditions**: each regime CSV is loaded chronologically, $`y_t`$ is predicted from $`u_{t-h+1:t}`$ and $`y_{t-h:t-1}`$, and $`y_t`$ is never observed at target inference time.

---

### 1. Persistent Slow-State Conditioning (`use_slow`)

A low-frequency exponential moving average (EMA) process baseline $`\bar{u}_t = (1 - \rho)\bar{u}_{t-1} + \rho u_t`$ drives a **bounded mean-reverting SDE** that persists continuously across windows (`_slow_step`):

```math
\begin{aligned}
\alpha_t &= \alpha_{\max}\,\sigma(\alpha_{\mathrm{raw}}) + \varepsilon, \\
f_t &= F_{\max}\tanh\bigl(W_u \bar{u}_t\bigr), \\
c_t &= C_{\max}\tanh\left(\frac{c_{t-1} + \Delta t\,\varepsilon_s\bigl(-\alpha_t \odot c_{t-1} + f_t\bigr)}{C_{\max}}\right).
\end{aligned}
```

Two auxiliary diagonal variances are propagated alongside the slow mean: a continuous diffusion variance $`v_{\mathrm{cont},t}`$ with linear propagation factor $`a_t = 1 - \Delta t\,\varepsilon_s\,\alpha_t`$, and the jump variance $`v_{\mathrm{jump},t}`$ defined in §2 (both clipped to $`[0, 10^6]`$):

```math
v_{\mathrm{cont},t} = a_t^{\odot 2} \odot v_{\mathrm{cont},t-1} + b_t^{\odot 2}\,\Delta t\,\varepsilon_s, \qquad b_t = \mathrm{softplus}\bigl(g_b(\phi(c_{t-1}))\bigr) + \varepsilon,
```

where $`\phi(c) = \tanh(c / s_c)`$. The slow state modulates the fast prior mean via a **bounded gain/bias FiLM path paired with a drift-selective scalar gate** (`_slow_modulate`):

```math
\begin{aligned}
[r_\gamma;\, r_\beta] &= W_m\,\phi(c_t) + b_m, \qquad \gamma = 1 + s_\gamma\tanh(r_\gamma), \qquad \beta = s_\beta\tanh(r_\beta), \\
\Delta\mu_{\mathrm{raw}} &= (\gamma - 1) \odot \mu_{\mathrm{base}} + \beta, \qquad \Delta\mu = B_s\tanh\left(\frac{\Delta\mu_{\mathrm{raw}}}{B_s}\right), \\
d_{s,t} &= \frac{\Delta t\,\varepsilon_s}{\sqrt{d_c}}\,\bigl\lVert -\alpha_t \odot c_t + f_t \bigr\rVert_2, \qquad g_{s,t} = \sigma\Bigl(G_\eta\bigl([\phi(c_t);\,\log(1 + d_{s,t})]\bigr)\Bigr), \\
\mu_{\mathrm{pri}} &= \mu_{\mathrm{base}} + g_{s,t}\,\Delta\mu.
\end{aligned}
```

Here $`B_s`$ enforces an elementwise correction budget and $`d_{s,t}`$ is the normalized slow-drift score. $`W_m`$ and $`b_m`$ are initialized to **exact zeros** and the gate bias to $-2.5$, so enabling the slow branch starts as a strict no-op and opens only when supported by data.

---

### 2. Compensated Jump-Moment Modelling (`use_jump`)

Abrupt condition transitions are captured through **conditional second moments rather than sampled jump events**. Jump intensity is driven by the preceding slow state and the process covariate innovation $`\delta u_t = u_t - \bar{u}_{t-1}`$:

```math
\begin{aligned}
\lambda_t &= \lambda_{\max}\,\sigma\Bigl(W_\lambda\bigl[\phi(c_{t-1});\,\delta u_t\bigr] + b_\lambda\Bigr), \\
\mathbb{E}[\Delta c_J] &= 0, \qquad \mathrm{Var}(\Delta c_J) = \lambda_t\,s_J^{\odot 2}\,\Delta t, \qquad s_J = \mathrm{softplus}(\ell_J) + \varepsilon, \\
v_{\mathrm{jump},t} &= a_t^{\odot 2} \odot v_{\mathrm{jump},t-1} + \lambda_t\,s_J^{\odot 2}\,\Delta t.
\end{aligned}
```

Because the jump is *compensated* ($`\mathbb{E}[\Delta c_J] = 0`$), no ungrounded mean bias is injected. Both continuous slow variance and jump variance load onto the fast prior through a single shared loading matrix $`M \in \mathbb{R}^{d_z \times d_c}`$:

```math
v_{\mathrm{pri}} = v_{\mathrm{base}} + s_v\,(M \odot M)\,v_{\mathrm{cont}} + (M \odot M)\,v_{\mathrm{jump}}.
```

Note the intentional asymmetry: the continuous slow variance is attenuated by $`s_v \in [0, 1]`$, whereas the jump variance is unattenuated.

---

### 3. Moment-Aware Quadratic Quality Prediction

The quality observation head is parameterized as a quadratic map with bounded diagonal curvature, yielding an **exact closed-form Gaussian first moment** so that latent variance changes directly inform the point prediction:

```math
\begin{aligned}
g_\theta(z) &= W_y z + b_y + \frac{1}{2}\sum_{i=1}^{d_z} \kappa_i z_i^2, \qquad \kappa = \kappa_{\max}\tanh(\kappa_{\mathrm{raw}}), \\
\widehat{y}_t &= \mathbb{E}\bigl[g_\theta(z)\bigr] = W_y \mu_{\mathrm{pri}} + b_y + \frac{1}{2}\sum_{i=1}^{d_z} \kappa_i\Bigl((\mu_{\mathrm{pri}})_i^2 + (v_{\mathrm{pri}})_i\Bigr).
\end{aligned}
```

This is a shared nuisance parameterization across all proposed-model ablations rather than a fourth separate contribution: it provides the exact mathematical pathway by which zero-mean jump variance enters $`\widehat{y}_t`$. `LegacyOCNDPLVM` retains a strictly linear observation head ($`\kappa \equiv 0`$).

---

### 4. Hamiltonian-Consistent Control (`use_hamiltonian`)

A strictly convex, context-dependent quadratic value function is constructed so its state Hessian $P$ is positive definite by construction via a lower-triangular Cholesky factor $R$ with positive diagonal:

```math
\begin{aligned}
V_\omega(z, \xi_t) &= a_t + q_t^\top z + \frac{1}{2}\,z^\top P z, \qquad P = R R^\top + \varepsilon I \succ 0, \\
\xi_t &= \bigl[\tilde{y}_t;\,\log(1 + v_{\mathrm{pri}})\bigr], \qquad \nabla_z V_\omega(z, \xi_t) = q_t + P z, \\
H(\nu; p_t) &= \frac{1}{2}\lVert \nu \rVert_2^2 + p_t^\top L\nu, \qquad L = \mathrm{diag}\bigl(\mathrm{softplus}(\ell_L) + \varepsilon\mathbf{1}\bigr), \\
\nu^* &= -L^\top \nabla_z V_\omega(\mu_{\mathrm{pri}}, \xi_t).
\end{aligned}
```

Because $`\nabla_\nu^2 H = I \succ 0`$, $`\nu^*`$ is the **unique** minimizer and satisfies the local Hamiltonian stationarity condition $`\nu^* + L^\top p_t = 0`$ analytically, replacing unconstrained control approximation. Here $`\tilde{y}_t`$ equals the observed $`y_t`$ at historical steps and the model's own $`\widehat{y}_t`$ at the unobserved target step (ground-truth $`y_t`$ is never leaked). Crucially, $`\xi_t`$ deliberately **excludes** $`c_t`$, ensuring the `H` $`\to`$ `S+H` ablation changes exactly one mechanism.

The analytical control yields a controlled proposal mean $`\mu_{\mathrm{ctrl}} = \mu_{\mathrm{pri}} + \Delta t\,L\nu^*`$, paired with variance $`v_{\mathrm{ctrl}}`$ from the control head, and merged with the prior via **stabilized precision-weighted fusion**:

```math
\begin{aligned}
d &= v_{\mathrm{pri}} + v_{\mathrm{ctrl}} + \varepsilon, \qquad w_{\mathrm{pri}} = \frac{v_{\mathrm{ctrl}}}{d}, \qquad w_{\mathrm{ctrl}} = \frac{v_{\mathrm{pri}}}{d}, \\
\mu_{\mathrm{post}} &= w_{\mathrm{pri}} \odot \mu_{\mathrm{pri}} + w_{\mathrm{ctrl}} \odot \mu_{\mathrm{ctrl}}, \qquad v_{\mathrm{post}} = \frac{v_{\mathrm{pri}} \odot v_{\mathrm{ctrl}}}{d} + \varepsilon.
\end{aligned}
```

Consequently, a jump-inflated prior variance $`v_{\mathrm{pri}}`$ *automatically* increases the fusion weight $`w_{\mathrm{ctrl}}`$ placed on the analytical control proposal — coupling all three mechanisms coherently.

---

### 5. Training Objective & Protocol

The model is trained jointly end-to-end (no backbone parameters are frozen) under:

```math
\begin{aligned}
\mathcal{L} &= \mathcal{L}_{\mathrm{pred}} + \mathcal{L}_{\mathrm{ctrl}} + \mathcal{R}_{\mathrm{jump}} + \mathcal{R}_{\mathrm{slow}}, \\
\mathcal{L}_{\mathrm{pred}} &= \frac{1}{B}\sum_{b=1}^{B} \bigl(\widehat{y}_{b,T} - y_{b,T}\bigr)^2, \\
\mathcal{L}_{\mathrm{ctrl}} &= \frac{1}{2 B T}\sum_{b=1}^{B}\sum_{j=2}^{T} \lVert \nu^*_{b,j} \rVert_2^2, \\
\mathcal{R}_{\mathrm{jump}} &= \frac{\eta_J}{B T}\sum_{b=1}^{B}\sum_{t=1}^{T} \frac{\lambda_{b,t}}{\max(\lambda_{\max}, 10^{-8})}, \\
\mathcal{R}_{\mathrm{slow}} &= \frac{\eta_s}{B T}\sum_{b=1}^{B}\sum_{t=1}^{T} \bigl[\max(0,\, r_{b,t} - \tau_s)\bigr]^2, \qquad r_{b,t} = \frac{\lVert \Delta\mu_{\mathrm{slow},b,t} \rVert_2}{\lVert \mu_{\mathrm{base},b,t} \rVert_2 + \varepsilon}.
\end{aligned}
```

Both auxiliary regularizers are intentionally weak ($`\eta_J = 2\times 10^{-4}`$, $`\eta_s = 5\times 10^{-4}`$, $`\tau_s = 0.05`$).

**Key Protocol Guarantees:**

- **Condition-balanced chronological training** (`train_epoch_persistent_slow`): every operating condition receives exactly $`\lceil n_i / L_{\mathrm{tbptt}} \rceil`$ optimizer chunks per epoch, preventing long regimes from dominating short ones (asserted at runtime).
- **Persistent TBPTT**: truncated backpropagation detaches the computation graph across segments while **never resetting the numerical slow state**, preserving true cross-window continuity within each condition.
- **Leak-free test-time warm-up**: the slow state is warmed using `train + val` process covariates only; no validation target $y$ is accessed.
- **Strict offline inference**: no parameter updates occur on the test split for any method (`protocol.json` records `online_parameter_update: False`).

### Default Hyperparameters

Defaults (`configs/default_config.txt`), shared across all reported experiments:

| Group | Configuration |
| :--- | :--- |
| **Structure** | $`d_z = 8`$, $`d_c = 4`$, history $h = 8$, horizon $H = 1$, `rnn_dim = 32`, `rnn_layers = 2`, `control_dim = 8`, `hidden = 32` |
| **Optimizer** | Adam with four learning-rate groups: `lr_fast = 1e-3`, `lr_slow = 2e-4`, `lr_jump = 5e-4`, `lr_value = 1e-3`; grad-clip `5.0`; `batch_size = 128` |
| **Bounds & Scales** | $`C_{\max} = 3.0`$, $`F_{\max} = 0.15`$, $`s_c = 1.50`$, $`\alpha_{\max} = 0.20`$, $`s_\gamma = 0.05`$, $`s_\beta = 0.05`$, $`B_s = 0.10`$, $`s_v = 0.25`$, $`M_{\mathrm{init}} = 0.50`$, $`\ell_{J,\mathrm{init}} = -2.0`$ |
| **Gate Initialization** | `slow_gate_bias_init = -2.50`, `jump_intensity_bias_init = -2.5` |
| **Training Schedule** | `epochs = 40`, `patience = 8`, `slow_tbptt = 128` |

---

## Datasets

Four industrial datasets from **distinct processing units of a single chemical plant**.

> [!IMPORTANT]
> **Proprietary Data Notice**: The plant datasets and derived split manifests are **not redistributed** in this repository. The `data/` directory contains only per-dataset `dataset_info.json` specifications (columns, shapes, target rules, and split strategy). `experiments/prepare_teacher_datasets.py` regenerates the CSVs and manifests from the original plant archives.

| Code | Industrial Unit | Process Inputs ($`d_u`$) | Quality Target (Last CSV Column) | Regimes | Total Rows |
| :--- | :--- | :---: | :--- | :---: | :---: |
| `CO2ABS` | $`\text{CO}_2`$ absorption column | 11 | `quality_last_column` | 1 (`state1`) | 30,000 |
| `CO2COMP` | $`\text{CO}_2`$ four-stage compression ($`\text{O}_2`$ content) | 13 | `AI3012` | 4 (`state1`–`state4`) | 617,526 |
| **HLT** (`HLT4`) | High-low temperature shift converter (**two-regime subset**) | 26 | Column `11` (original index 11) | 2 (`state1`, `state2`) | 20,000 |
| `REFORMER` | Primary reformer (一段炉) | 13 | `AR03001.PV` | 1 (`state1`) | 14,000 |

> The final experiments use the **two-regime HLT subset** (`state1` and `state2`, 10,000 rows each; 20,000 rows total) rather than the earlier 4-mode `HLT4` (`mode1`–`mode4`, 2,535 rows) dataset. For CLI compatibility, the code retains `--dataset HLT4` and `data/HLT4/{train,val,test}/state{1,2}.csv` as the directory and runner identifier. Superseded legacy datasets (`HLT`, `PD`) are not shipped and are rejected by `--dataset`.

### Expected Directory Layout & Loader Contract

`src/data.py` globs `*.csv` per split, treating each file stem as the regime name:

```text
data/<DATASET>/
├── dataset_info.json
├── train/<regime>.csv
├── val/<regime>.csv
└── test/<regime>.csv
```

The loader enforces strict invariants (raising `ValueError` on violation): the **last column is the quality target** and all preceding columns are process covariates; the header of the first training file is authoritative and must match across `train`/`val`/`test` in exact column order; regime name sets must match identically across splits.

**Regime-Balanced Chronological Split.** Each regime is split chronologically ($60/20/20$ by default), never shuffled, and no rolling window crosses a regime or split boundary. A process-only jump score computed on train-standardized covariates ($`\mathrm{ema\_rate} = 0.05`$),

```math
s_t = \frac{\lVert x_t - \mathrm{EMA}_{t-1}(x) \rVert_2}{\sqrt{d_x}},
```

defines a **train-prefix $`q_{95}`$ threshold**. A split boundary is shifted to the nearest legal boundary only if a segment would otherwise contain zero $`q_{95}`$ jump episodes, and never cuts inside an episode. `CO2ABS`, `REFORMER`, and all four `CO2COMP` regimes retain the default $60/20/20$ chronological split. For the **two-regime HLT subset** (`state1`, `state2`, 10,000 rows each), the overall split is exact $60/20/20$ (`12,000 / 4,000 / 4,000` rows; `11,984 / 3,984 / 3,984` effective $H=1, h=8$ windows) with fixed final 20% test segments (`8001–10000` per regime): `state1` uses `1–5900` / `5901–8000` / `8001–10000` ($59/21/20$) and `state2` uses `1–6100` / `6101–8000` / `8001–10000` ($61/19/20$), selected strictly on the first 8,000 development points without accessing test data. **No test target is ever used to construct or select splits**, and scalers are fitted strictly on the training split pooled across regimes.

---

## Evaluation Protocol

All metrics in `src/metrics.py` are evaluated in **original target units** (predictions are inverse-scaled prior to scoring), with residual $`e_i = \widehat{y}_i - y_i`$:

| Metric | Mathematical Definition |
| :--- | :--- |
| **RMSE** | $`\sqrt{\frac{1}{n}\sum_{i=1}^{n} e_i^2}`$ |
| **MAE** | $`\frac{1}{n}\sum_{i=1}^{n} \lvert e_i \rvert`$ |
| **MAPE** | $`\frac{100}{n}\sum_{i=1}^{n} \frac{\lvert e_i \rvert}{\mathrm{denom}_i}`$, where $`\mathrm{denom}_i = \lvert y_i \rvert`$ if $`\lvert y_i \rvert > 10^{-8}`$ else $`\overline{\lvert y \rvert} + 10^{-8}`$ (guarded) |
| **$`\text{R}^2`$** | $`1 - \dfrac{\sum_{i=1}^{n} e_i^2}{\sum_{i=1}^{n}(y_i - \bar{y})^2 + 10^{-12}}`$ |
| **SEP** | $`\sqrt{\dfrac{1}{n-1}\sum_{i=1}^{n}(e_i - \bar{e})^2}`$ — dispersion of *centered* residuals |
| **Bias & BiasSE** | $`\bar{e} = \frac{1}{n}\sum_{i=1}^{n} e_i`$, $`\quad \mathrm{BiasSE} = \dfrac{\mathrm{SEP}}{\sqrt{n}}`$ |

Two aggregation levels are tracked per run:

- **Macro (`macro_*`)** — unweighted arithmetic mean across regimes plus regime-level SEM. **All headline RMSE, MAE, and SEP values in this repository and manuscript are macro-averaged.**
- **Pooled (`pooled_r2`)** — $`\text{R}^2`$ computed once over all concatenated test samples (the manuscript reports pooled $`\text{R}^2`$; there is no separate $`Q^2`$).

For single-regime datasets (`CO2ABS`, `REFORMER`), per-seed regime-level `_se` columns collapse to `0.0`; uncertainty is quantified across **five random seeds (`1024, 2048, 4096, 8192, 16384`)** reported as $`\text{mean} \pm \text{SEM}`$ ($`\mathrm{std}(\mathrm{ddof}=1)/\sqrt{5}`$). Seeds affect initialization and chronological chunk ordering only; data splits remain fixed.

**Regime-Stratified Mechanism Analysis.** Manuscript Figures 4–6 stratify *frozen* per-run predictions using process-only scores without retraining:

```math
s_{\mathrm{drift},t} = \frac{\lVert \mathrm{EMA}_t(x) - \mathrm{EMA}_{t-L}(x) \rVert_2}{\sqrt{d_x}}, \qquad s_{\mathrm{jump},t} = \frac{\lVert x_t - \mathrm{EMA}_{t-1}(x) \rVert_2}{\sqrt{d_x}},
```

partitioning samples into `low`/`medium`/`high_drift` and `normal`/`transition`/`abrupt` bins using train-only thresholds (never touching $y$). Paired RMSE reductions are defined as:

```math
\Delta\mathrm{RMSE}\% = 100 \cdot \frac{\mathrm{RMSE}_{\mathrm{ref}} - \mathrm{RMSE}_{\mathrm{cand}}}{\mathrm{RMSE}_{\mathrm{ref}}}
```

for the six principled pathway pairs (`base` $`\to`$ `slow_only`, `hamiltonian_only` $`\to`$ `no_jump`, `no_slow` $`\to`$ `full` for Slow; `base` $`\to`$ `jump_only`, `hamiltonian_only` $`\to`$ `no_slow`, `no_jump` $`\to`$ `full` for Jump), alongside mechanism-activation diagnostics (mean $`\lambda`$ ratio `abrupt`/`normal`, $`\mathrm{Spearman}(\lambda, s_{\mathrm{jump}})`$, `slow_to_base_ratio` `high`/`low` drift, and lag-1 slow-mean autocorrelation). All required columns are saved in each run's `predictions.csv`.

---

## Ablation Switches

Use `--variant` in `experiments/run_experiment.py` to select any mechanism configuration:

| `--variant` | Slow | Jump | Hamiltonian | Role |
| :--- | :---: | :---: | :---: | :--- |
| `base_reproduction` | – | – | – | Matched in-model baseline (same backbone & protocol, no new mechanism) |
| `slow_only` | ✓ | – | – | **S** |
| `jump_only` | – | ✓ | – | **J** |
| `hamiltonian_only` | – | – | ✓ | **H** |
| `slow_jump` | ✓ | ✓ | – | **S+J** |
| `no_hamiltonian` | ✓ | ✓ | – | S+J (alias of `slow_jump`, kept for subtraction-style tables) |
| `no_slow` | – | ✓ | ✓ | **J+H** |
| `no_jump` | ✓ | – | ✓ | **S+H** |
| `full` | ✓ | ✓ | ✓ | **Full = DTH-PLVM** |
| `full_no_slow_gate` | ✓ | ✓ | ✓ | Forces $`g_{s,t} \equiv 1`$ (ablates drift-selective gate) |
| `full_no_moment` | ✓ | ✓ | ✓ | Plug-in decoder $`g_\theta(\mathbb{E}[z])`$, removes covariance term |
| `full_no_jump_innovation` | ✓ | ✓ | ✓ | Feeds $`\mathbf{0}`$ instead of $`\delta u_t`$ to jump intensity |
| `full_no_jump_sparsity` | ✓ | ✓ | ✓ | Disables $`\mathcal{R}_{\mathrm{jump}}`$ |

> Do not double-count `slow_jump` and `no_hamiltonian` when aggregating results. `configs/ablation_matrix_complete.csv` runs all 13 variants for both `tts_oc_ndplvm` and `legacy_oc_ndplvm` across all datasets.

---

## Results

All reported values come directly from the manuscript (*Dual-Timescale Hamiltonian Consistency Probabilistic Latent Variable Model for Industrial Soft Sensing*, IEEE TII draft). Because this release omits raw plant data and `result/` archives, these tables serve as the reference benchmark produced by the code here.

### Comparison with Existing Methods (Table I)

Five seeds ($`\text{mean} \pm \text{SEM}`$), unified protocol. RMSE, MAE, and SEP for `CO2ABS`, `CO2COMP`, and `HLT` are scaled by $`10^{-3}`$; `REFORMER` is in original target units. Best mean per dataset and metric is shown in **bold**.

#### CO2ABS ($`\times 10^{-3}`$)

| Model | Macro RMSE ↓ | Macro MAE ↓ | Macro SEP ↓ | Pooled $`\text{R}^2`$ ↑ |
| :--- | :---: | :---: | :---: | :---: |
| OC-NDPLVM | 2.696 ± 0.342 | 2.125 ± 0.225 | 2.357 ± 0.231 | 0.4397 ± 0.1521 |
| NDPLVM | 7.427 ± 0.650 | 6.395 ± 0.664 | 5.509 ± 0.651 | −3.1193 ± 0.6876 |
| DPLVM | 12.346 ± 1.915 | 11.111 ± 1.626 | 7.164 ± 1.703 | −11.1061 ± 3.6377 |
| NPLVR | 15.557 ± 2.329 | 13.532 ± 2.243 | 11.754 ± 1.715 | −18.1063 ± 6.0924 |
| PDTM | 7.813 ± 0.619 | 6.741 ± 0.588 | 5.845 ± 0.621 | −3.5336 ± 0.7047 |
| DBPSFA | 15.703 ± 1.285 | 13.676 ± 1.156 | 12.259 ± 1.405 | −17.3448 ± 3.0064 |
| DMVAER | 7.905 ± 0.668 | 6.798 ± 0.652 | 6.188 ± 0.453 | −3.6571 ± 0.7431 |
| **DTH-PLVM** | **1.165 ± 0.372** | **1.004 ± 0.373** | **0.708 ± 0.051** | **0.8615 ± 0.0894** |

#### CO2COMP ($`\times 10^{-3}`$)

| Model | Macro RMSE ↓ | Macro MAE ↓ | Macro SEP ↓ | Pooled $`\text{R}^2`$ ↑ |
| :--- | :---: | :---: | :---: | :---: |
| OC-NDPLVM | 3.328 ± 0.050 | 2.613 ± 0.044 | 3.234 ± 0.033 | 0.9465 ± 0.0014 |
| NDPLVM | 7.677 ± 0.193 | 6.263 ± 0.189 | 5.880 ± 0.103 | 0.7248 ± 0.0133 |
| DPLVM | 11.692 ± 0.053 | 9.895 ± 0.048 | 7.824 ± 0.024 | 0.3588 ± 0.0060 |
| NPLVR | 7.616 ± 0.161 | 6.254 ± 0.163 | 5.979 ± 0.099 | 0.7241 ± 0.0113 |
| PDTM | 7.256 ± 0.352 | 5.877 ± 0.319 | 5.834 ± 0.169 | 0.7466 ± 0.0310 |
| DBPSFA | 8.091 ± 0.365 | 6.600 ± 0.276 | 6.273 ± 0.278 | 0.6859 ± 0.0251 |
| DMVAER | 7.390 ± 0.242 | 6.102 ± 0.218 | 5.543 ± 0.112 | 0.7449 ± 0.0163 |
| **DTH-PLVM** | **3.178 ± 0.012** | **2.489 ± 0.010** | **3.130 ± 0.014** | **0.9497 ± 0.0005** |

#### HLT (Two-Regime Subset, CLI id `HLT4`, $`\times 10^{-3}`$)

| Model | Macro RMSE ↓ | Macro MAE ↓ | Macro SEP ↓ | Pooled $`\text{R}^2`$ ↑ |
| :--- | :---: | :---: | :---: | :---: |
| OC-NDPLVM | 16.308 ± 0.943 | 12.601 ± 0.888 | 14.245 ± 0.473 | 0.8765 ± 0.0146 |
| NDPLVM | 19.038 ± 1.224 | 15.621 ± 1.130 | 13.396 ± 0.766 | 0.8271 ± 0.0220 |
| DPLVM | 18.672 ± 0.099 | 14.688 ± 0.091 | 18.182 ± 0.072 | 0.8405 ± 0.0017 |
| NPLVR | 19.179 ± 0.667 | 15.137 ± 0.581 | 15.800 ± 0.270 | 0.8298 ± 0.0118 |
| PDTM | 17.740 ± 0.842 | 13.835 ± 0.779 | 14.880 ± 0.463 | 0.8523 ± 0.0144 |
| DBPSFA | 19.786 ± 0.455 | 15.738 ± 0.409 | 16.553 ± 0.393 | 0.8193 ± 0.0083 |
| DMVAER | 17.133 ± 1.268 | 13.900 ± 1.334 | 12.618 ± 0.694 | 0.8575 ± 0.0225 |
| **DTH-PLVM** | **12.560 ± 0.714** | **8.958 ± 0.545** | **11.565 ± 0.709** | **0.9220 ± 0.0087** |

#### REFORMER (Original Scale)

| Model | Macro RMSE ↓ | Macro MAE ↓ | Macro SEP ↓ | Pooled $`\text{R}^2`$ ↑ |
| :--- | :---: | :---: | :---: | :---: |
| OC-NDPLVM | 1.7797 ± 0.3704 | 1.5275 ± 0.3515 | 0.9538 ± 0.1281 | −1.6535 ± 0.9868 |
| NDPLVM | 4.2266 ± 0.1804 | 4.0216 ± 0.1794 | 1.2987 ± 0.0489 | −11.8487 ± 1.1056 |
| DPLVM | 3.2051 ± 0.1830 | 2.9475 ± 0.1940 | 1.2533 ± 0.0136 | −6.4306 ± 0.8067 |
| NPLVR | 3.3447 ± 0.0909 | 3.0881 ± 0.0975 | 1.2832 ± 0.0115 | −7.0116 ± 0.4362 |
| PDTM | 3.8980 ± 0.1326 | 3.6853 ± 0.1433 | 1.2650 ± 0.0182 | −9.8992 ± 0.7451 |
| DBPSFA | 3.5845 ± 0.0694 | 3.3420 ± 0.0781 | 1.2947 ± 0.0252 | −8.1879 ± 0.3626 |
| DMVAER | 4.4333 ± 0.0644 | 4.2474 ± 0.0648 | 1.2703 ± 0.0106 | −13.0453 ± 0.4108 |
| **DTH-PLVM** | **0.6266 ± 0.0042** | **0.4158 ± 0.0061** | **0.6248 ± 0.0040** | **0.7196 ± 0.0037** |

> [!TIP]
> **Key Takeaway**: DTH-PLVM achieves the lowest mean macro RMSE across **all four** industrial units, with the largest margins on `CO2ABS` and `REFORMER` (flipping pooled $`\text{R}^2`$ from negative for every external baseline to `+0.7196`). The larger baseline errors on `CO2ABS` and `REFORMER` reflect model–process suitability under strong regime shifts rather than general failure of those baselines (which remain competitive on `CO2COMP` and `HLT`).

---

### Ablation Study (Table II)

Five core configurations under the identical protocol (same units as Table I: $`\times 10^{-3}`$ for `CO2ABS`, `CO2COMP`, `HLT`). **S** = Slow-state conditioning, **J** = Jump-moment modelling, **H** = Hamiltonian control, **Full** = S + J + H = DTH-PLVM.

| Dataset | Config | Macro RMSE ↓ | Macro MAE ↓ | Macro SEP ↓ | Pooled $`\text{R}^2`$ ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **CO2ABS** | H | 1.205 ± 0.266 | 1.030 ± 0.264 | 0.742 ± 0.043 | 0.8744 ± 0.0584 |
| | S+H | 0.868 ± 0.096 | 0.679 ± 0.093 | 0.756 ± 0.070 | 0.9427 ± 0.0118 |
| | J+H | **0.734 ± 0.032** | **0.573 ± 0.029** | **0.660 ± 0.037** | **0.9607 ± 0.0034** |
| | S+J | 4.608 ± 0.657 | 4.067 ± 0.680 | 2.513 ± 0.136 | −0.6636 ± 0.3981 |
| | Full | 1.165 ± 0.372 | 1.004 ± 0.373 | 0.708 ± 0.051 | 0.8615 ± 0.0894 |
| **CO2COMP** | H | 3.214 ± 0.023 | 2.502 ± 0.013 | 3.157 ± 0.030 | 0.9487 ± 0.0008 |
| | S+H | 3.186 ± 0.025 | 2.497 ± 0.020 | 3.135 ± 0.015 | 0.9497 ± 0.0008 |
| | J+H | **3.173 ± 0.024** | **2.486 ± 0.019** | **3.125 ± 0.014** | **0.9501 ± 0.0009** |
| | S+J | 3.392 ± 0.056 | 2.633 ± 0.030 | 3.304 ± 0.055 | 0.9444 ± 0.0015 |
| | Full | 3.178 ± 0.012 | 2.489 ± 0.010 | 3.130 ± 0.014 | 0.9497 ± 0.0006 |
| **HLT** | H | 12.980 ± 0.680 | 9.510 ± 0.527 | 11.512 ± 0.688 | 0.9186 ± 0.0095 |
| | S+H | **11.861 ± 0.571** | **8.777 ± 0.384** | **10.540 ± 0.600** | **0.9327 ± 0.0075** |
| | J+H | 12.414 ± 0.423 | 8.982 ± 0.296 | 11.116 ± 0.565 | 0.9246 ± 0.0059 |
| | S+J | 21.393 ± 2.555 | 17.334 ± 2.214 | 18.828 ± 1.928 | 0.7759 ± 0.0530 |
| | Full | 12.560 ± 0.714 | 8.958 ± 0.545 | 11.565 ± 0.709 | 0.9220 ± 0.0087 |
| **REFORMER** | H | 0.6400 ± 0.0054 | 0.4313 ± 0.0051 | 0.6351 ± 0.0048 | 0.7075 ± 0.0050 |
| | S+H | 0.6280 ± 0.0040 | 0.4246 ± 0.0055 | 0.6243 ± 0.0039 | 0.7184 ± 0.0035 |
| | J+H | 0.6283 ± 0.0049 | **0.4144 ± 0.0038** | **0.6233 ± 0.0035** | 0.7181 ± 0.0044 |
| | S+J | 1.6261 ± 0.2431 | 1.3466 ± 0.2093 | 1.0238 ± 0.1159 | −1.0569 ± 0.5382 |
| | Full | **0.6266 ± 0.0042** | 0.4158 ± 0.0061 | 0.6248 ± 0.0040 | **0.7196 ± 0.0037** |

**Empirical Findings:**

- **Process-dependent benefit of S and J**: `CO2ABS` peaks with `J+H`, `HLT` with `S+H`, and `CO2COMP` gains modestly over an already strong `H`-only predictor.
- **Hamiltonian control (H) is consistently critical**: removing `H` (`S+J`) degrades RMSE across all four datasets — severely on `CO2ABS` and `HLT` — confirming the central role of analytical posterior control.
- **Non-additive interactions**: combining `S` and `J` need not strictly dominate every reduced configuration (`S+H` or `J+H`); mean- and variance-conditioning strengths should match process dynamics.
- **Second-moment pathway**: since $`\mathbb{E}[\Delta c_J] = 0`$, jump-driven gains enter point estimates strictly via the quadratic observation map through learned (possibly signed) curvature coefficients $`\kappa_i`$.

---

### Paired Gains & Error Decomposition

Conditional macro-RMSE reductions computed directly from Table II means via $`100\cdot(\mathrm{RMSE}_{\mathrm{ref}} - \mathrm{RMSE}_{\mathrm{cand}})/\mathrm{RMSE}_{\mathrm{ref}}`$ (Figures 4–5):

| Pathway Addition | CO2ABS | CO2COMP | HLT | REFORMER |
| :--- | :---: | :---: | :---: | :---: |
| **`+H`** (`S+J` $`\to`$ `Full`) | **74.7%** reduction | 6.3% reduction | **41.3%** reduction | **61.5%** reduction |
| **`+Slow`** (`H` $`\to`$ `S+H`) | **28.0%** reduction | 0.87% reduction | **8.6%** reduction | 1.9% reduction |
| **`+Jump`** (`H` $`\to`$ `J+H`) | **39.1%** reduction | 1.3% reduction | 4.4% reduction | 1.8% reduction |

Separating error structure (Figure 6): `J+H` reduces RMSE and MAE on `CO2ABS` substantially more than SEP, and `S+H` exhibits the same pattern on `HLT`. Because SEP reflects centered residual dispersion whereas RMSE/MAE also include persistent bias, these gains primarily correct **level/offset errors** rather than merely shrinking residual variance.

---

### Internal-State Trace (Table III)

Evaluated on `REFORMER` (`Full`, seed `1024`) at abrupt target $t = 1140$ (where the abruptness score exceeds the $`q_{95}`$ threshold), using **fixed** `Full`-model weights and history (variances averaged across the $`d_z = 8`$ latent dimensions, predictions in original quality units):

| Prior-Moment Quantity | Value | Stepwise Prediction | Value |
| :--- | :---: | :--- | :---: |
| Slow mean shift norm | `0.000471` | Base-prior prediction | `5.449216` |
| Base mean prior variance | `1.279461` | `+ Slow mean` | `5.450049` |
| Slow added mean variance | `0.003646` | `+ Slow variance` | `5.450028` |
| Jump added mean variance | `0.027715` | `+ Jump variance` | `5.449869` |
| Final mean prior variance | `1.310821` | Observed quality $`y_t`$ | `4.860148` |
| Last posterior shift norm | `0.607902` | Final absolute error | `0.589720` |

At this abrupt step, the jump variance contribution is $`\approx \mathbf{7.6\times}`$ larger than the continuous slow variance contribution (`0.027715 / 0.003646`), while the signed decoder shifts are positive for slow-mean and negative for slow/jump variance — directly verifying the second-moment curvature pathway ($`\kappa_i`$ can be negative). Together with the algebraic stationarity of $`\nu^*`$, this provides a mechanism-level explanation of the dataset-level ablations.

---

### Sensitivity & Robustness (Tables IV & V)

One-at-a-time perturbation of eight key hyperparameters (Figure 9, Table V) across all four datasets:

| Mechanism | Hyperparameter | Lower | Default | Higher |
| :--- | :--- | :---: | :---: | :---: |
| **Slow** | Time-scale factor $`\varepsilon_s`$ | 0.05 | **0.10** | 0.20 |
| | EMA rate $`\rho`$ | 0.005 | **0.010** | 0.020 |
| | Slow mean bound $`B_s`$ | 0.05 | **0.10** | 0.20 |
| | Continuous-variance scale $`s_v`$ | 0.125 | **0.250** | 0.500 |
| **Jump** | Intensity cap $`\lambda_{\max}`$ | 0.10 | **0.20** | 0.40 |
| | Sparsity weight $`\eta_J`$ | $`1\times 10^{-4}`$ | **$`2\times 10^{-4}`$** | $`4\times 10^{-4}`$ |
| **Hamiltonian** | Diffusion init scale ($`\ell_L = \mathrm{softplus}^{-1}(1.35)`$) | 0.675 | **1.35** | 2.70 |
| | Value-network learning rate | $`5\times 10^{-4}`$ | **$`1\times 10^{-3}`$** | $`2\times 10^{-3}`$ |

Representative paired-seed macro-RMSE changes (Table IV; computed per seed relative to each dataset's own default):

| Dataset | Default Macro RMSE | Perturbation | Paired RMSE Change |
| :--- | :---: | :--- | :---: |
| CO2ABS | 1.165 ± 0.372 ($`\times 10^{-3}`$) | Diffusion init `1.35 → 0.675` | **+330.26 ± 158.47%** |
| CO2COMP† | 3.364 ± 0.051 ($`\times 10^{-3}`$) | Diffusion init `1.35 → 0.675` | −1.45 ± 1.13% |
| HLT | 3.931 ± 1.103 ($`\times 10^{-3}`$) | Diffusion init `1.35 → 0.675` | **+473.91 ± 251.40%** |
| REFORMER | 0.6266 ± 0.0042 | Diffusion init `1.35 → 0.675` | +14.63 ± 5.44% |
| REFORMER | 0.6266 ± 0.0042 | Diffusion init `1.35 → 2.700` | +2.18 ± 0.76% |
| REFORMER | 0.6266 ± 0.0042 | Value LR `1e-3 → 2e-3` | +5.05 ± 1.80% |

> † `CO2COMP` sensitivity runs cap training windows at 80,000 per regime, so its default is not directly comparable to the full-window Table I result (`3.178`).

The dominant sensitivity is **asymmetric** with respect to the Hamiltonian diffusion initialization $L$: halving it sharply degrades RMSE on `CO2ABS` and `HLT`, whereas doubling it has mild impact, since $L$ scales both $`\nu^*`$ and the proposal step $`\Delta t\,L\nu^*`$. Practically, retain the backbone and tune diffusion initialization and pathway strengths to the target process dynamics.

---

## Running Experiments

### 1. Environment Setup

```bash
conda create -n dth python=3.11 -y && conda activate dth
pip install -r requirements.txt        # plus the PyTorch build matching your CUDA/CPU setup
```

PyTorch is required across `src/`. `scipy` is only needed by `experiments/prepare_teacher_datasets.py` when rebuilding CSVs from raw plant `.mat` archives. All training and evaluation code runs on CPU or GPU in pure PyTorch.

### 2. Single Experiment Run

```bash
python experiments/run_experiment.py \
  --dataset REFORMER --model tts_oc_ndplvm \
  --variant full --seed 2048 --device cuda:0 --epochs 40
```

Each run writes to `result/<DATASET>_H1_KNOWN_<model>_<variant>_s<seed>/`, where `protocol.json` records the authoritative execution protocol. Completed runs are skipped automatically unless `--overwrite` is supplied.

Quick CPU smoke test (completes in seconds):

```bash
python experiments/run_experiment.py \
  --dataset HLT4 --model tts_oc_ndplvm --variant full \
  --device cpu --epochs 1 --patience 1 --slow-tbptt 4 \
  --max-train-windows-per-condition 8 --max-test-points-per-condition 20 \
  --out-root ./result_smoke --overwrite
```

### 3. Matrices & Multi-GPU Launchers

```bash
python experiments/run_matrix.py --matrix configs/fair_core_matrix.csv --gpus 0,1,2,3,4,5 --epochs 40
bash scripts/run_fair_core_6gpu.sh --force           # verify + matrix
bash scripts/run_regime_balanced_recheck_6gpu.sh     # all 4 datasets, 30 epochs
bash scripts/run_paper_core_multiseed_6gpu.sh        # 4 datasets × 6 configs × 5 seeds
bash RUN_NEW_DATA.sh core|all|comparisons|multiseed  # top-level convenience dispatch
```

The `*_6gpu.sh` launchers assign one worker thread per device (`CUDA_VISIBLE_DEVICES=<id>` + `--device cuda:0`, `OMP_NUM_THREADS=4`), so any subset of GPUs works out of the box (e.g., `GPUS=0,1 bash scripts/run_fair_core_6gpu.sh --force`). The five-seed core matrices `configs/paper_core_multiseed_matrix.csv`, `multiseed_core_matrix.csv`, and `new_teacher_multiseed_matrix.csv` are byte-identical. Runs are keyed by `(dataset, model, variant, seed)` and are resumable (`metrics.csv` is skipped unless `--force`).

### 4. Output Artifacts

Each completed run emits every artifact required to assemble manuscript tables and stratified diagnostics:

```text
result/<DATASET>_H1_KNOWN_<model>_<variant>_s<seed>/
├── metrics.csv                 # macro_* and pooled_* across all six metrics + params/runtime
├── per_condition_metrics.csv   # per-regime metrics prior to macro averaging
├── predictions.csv             # per test target: true/pred/residual + 28 mechanism columns
├── predictions.npz             # NumPy archive of the same arrays
└── training_history.csv, model.pt, config.json, summary.json, protocol.json
```

### 5. Mechanism Self-Checks

```bash
python experiments/verify_core_math_consistency.py      # backbone equivalence + protocol invariants
python experiments/verify_original_sources_immutable.py # SHA-256 verification of original OC-NDPLVM
python experiments/verify_new_data_package.py           # data/ layout and regime consistency
python experiments/validate_teacher_datasets.py         # dataset_info.json vs CSV shape checks
```

> Run `verify_core_math_consistency.py` after any code edit: it verifies numerical equivalence to the backbone when all three flags are disabled, confirms persistent chronological training invariants, and asserts positive definiteness of the value Hessian $`P \succ 0`$.

---

## Notes and Caveats

- **Baseline reimplementations**: `ndplvm`, `dplvm`, `nplvr`, `pdtm`, `dbpsfa`, and `dmvaer` are independent PyTorch reimplementations under a unified interface preserving each method's core modelling idea (not official authors' code; `DMVAER` was additionally cross-checked against the Apache-2.0 InduTS-SS benchmark). See `docs/BASELINE_IMPLEMENTATION_NOTES.md` for per-method details and DOIs.
- **Immutable backbone anchors**: `legacy/` and `reference_original/` are deliberately duplicated byte-identical copies of the original OC-NDPLVM reproduction verified against `ORIGINAL_CODE_SHA256.txt`. Do not modify them.
- **Terminology**: `teacher_*` in filenames refers to datasets provided by our academic advisor — there is no teacher–student knowledge distillation anywhere in this codebase.
- **Scope of "Hamiltonian"**: refers strictly to the local analytical stationarity relation $`\nu^* = -L^\top \nabla_z V_\omega`$ for the parameterized strictly convex quadratic value subproblem, not global symplectic/Poisson conservation.
- **Release scope**: this release ships the model, training/evaluation engine, and experiment drivers; table-assembly scripts, regime-stratification aggregation scripts, split manifests, and raw proprietary plant data are excluded. Every per-run output required to reconstruct all tables is produced directly by the runners.

<details>
<summary><strong>Known stale entry points and legacy CLI flags (kept unmodified for archival reference)</strong></summary>

- `scripts/smoke_test.sh` passes `--dataset HLT`, which the current CLI rejects.
- `experiments/verify_final_mechanisms.py` checks gradients on `moment_curvature_network`, which was replaced by the closed-form quadratic moment path.
- `scripts/verify_data_integrity.sh` and `scripts/verify_teacher_data_integrity.sh` reference `DATA_SHA256.txt` / `TEACHER_UPLOAD_SHA256.txt` (excluded from this release).
- `configs/experiment_matrix.csv` and `configs/diagnostic_matrix.csv` predate the four-dataset switch; use the matrices listed in [Matrices & Multi-GPU Launchers](#3-matrices--multi-gpu-launchers).
- Several `*_6gpu.sh` launchers are `exec` redirects (e.g., `run_multiseed_core_6gpu.sh` executes `configs/new_teacher_multiseed_matrix.csv`).
- CLI flags `--moment-output-scale`, `--moment-curvature-max`, and `--moment-correction-max` are accepted and range-checked for backwards compatibility but are unused in forward passes; `--beta` and `--history-recon` apply only to non-OC PLVM baselines.

</details>

---

## Citation

If you find this work or codebase useful in your research, please cite:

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

**Backbone extended by this work:**

```bibtex
@article{chen2024ocndplvm,
  author  = {Z. Chen and H. Wang and G. Chen and Y. Ma and L. Yao and Z. Ge and Z. Song},
  title   = {Analyzing and Improving Supervised Nonlinear Dynamical Probabilistic Latent
             Variable Model for Inferential Sensors},
  journal = {IEEE Transactions on Industrial Informatics},
  volume  = {20},
  number  = {11},
  pages   = {13296--13307},
  year    = {2024},
  doi     = {10.1109/TII.2024.3435466}
}
```


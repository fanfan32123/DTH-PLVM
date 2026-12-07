# PLVM-centered baseline implementation notes

This package uses **H=1**, known-condition industrial soft sensing. Test-time model parameters are frozen for every method. Both legacy OC-NDPLVM and the proposed model retain the same uploaded rolling-window **fast** backbone: the current target is predicted from the previous history window, and it only becomes part of the next fast window after it has been observed. In the proposed slow variants only the newly added slow moments are carried continuously across windows; the original fast latent is not made persistent. No model updates trainable parameters on the test split. The paper-facing comparison table is centered on probabilistic latent-variable models rather than generic LSTM/MLP baselines.

## Important reproducibility statement

- `legacy_oc_ndplvm` is adapted from the reproduction scripts supplied with this project.
- `nplvr`, `dplvm`, `ndplvm`, `pdtm`, `dbpsfa`, and `dmvaer` are **independent PyTorch reimplementations** under the common interface in this package. They are designed to preserve each method's defining modeling idea, but they are **not claimed to be the original authors' official source code**.
- The DMVAER architecture was additionally cross-checked against the open-source **InduTS-SS** benchmark implementation (Apache-2.0), which exposes a global mode-related latent and a local dynamic latent variable.
- No method is allowed to update trainable parameters on the test split in this strict-scope package. This prevents online-learning machinery from becoming an unintended fourth contribution.

This wording should be retained in a thesis/paper if the independent reimplementations are used for reported numbers.

---

## 1. OC-NDPLVM (`legacy_oc_ndplvm`)

**Role:** closest predecessor and most important baseline.

**Implementation:** `src/model.py -> LegacyOCNDPLVM`.

It is architecture-anchored directly to the supplied reproduction structure: GRU covariate feature extraction, per-dimension PlanarFlow latent transition, label-conditioned control/inference correction, Gaussian information fusion, and linear latent-to-quality decoding. `experiments/verify_original_anchor.py` checks forward equivalence against the uploaded source.

**Reference:** Z. Chen et al., *Analyzing and Improving Supervised Nonlinear Dynamical Probabilistic Latent Variable Model for Inferential Sensors*, IEEE TII, 2024, DOI 10.1109/TII.2024.3435466.

---

## 2. NDPLVM without OC (`ndplvm`)

**Role:** isolates whether the OC/control correction itself matters.

**Implementation:** `src/plvm_baselines.py -> NDPLVMBaseline`.

A recurrent nonlinear latent-state model is used, but the inference state is obtained from process covariates only and there is **no label-conditioned OC correction**. This is intentionally close to the degradation described in the OC-NDPLVM paper when the control-signal module is removed.

Loss:

```text
L = MSE_y + beta_KL KL[q(z_t|u_1:t) || p(z_t|z_{t-1},u_1:t)] + history regression
```

---

## 3. DPLVM (`dplvm`)

**Role:** linear dynamic probabilistic latent-variable baseline.

**Implementation:** `src/plvm_baselines.py -> DPLVMBaseline`.

The model uses a linear Gaussian latent representation and a linear latent transition. A process decoder and quality regressor are trained jointly, while a dynamic KL term enforces consistency between the recognition distribution and the state-space prior.

Loss:

```text
L = MSE_y + lambda_x MSE(u_hat,u)
    + beta_KL KL[q(z_t|u_t) || p(z_t|z_{t-1})]
```

**Reference:** Z. Ge and X. Chen, *Dynamic Probabilistic Latent Variable Model for Process Data Modeling and Regression Application*, IEEE TCST, 2019, DOI 10.1109/TCST.2017.2767022.

---

## 4. NPLVR (`nplvr`)

**Role:** nonlinear but non-dynamic PLVM reference.

**Implementation:** `src/plvm_baselines.py -> NPLVRBaseline`.

A VAE extracts nonlinear probabilistic latent features from the currently available process measurements, followed by a latent-to-quality regression network. It intentionally does **not** add a recurrent state that is absent from the basic NPLVR idea.

Loss:

```text
L = MSE_y + lambda_x MSE(u_hat,u) + beta_KL KL[q(z|u)||N(0,I)]
```

**Reference:** B. Shen, L. Yao, and Z. Ge, *Nonlinear probabilistic latent variable regression models for soft sensor application: From shallow to deep structure*, Control Engineering Practice, 2020, 94:104198, DOI 10.1016/j.conengprac.2019.104198.

---

## 5. PDTM (`pdtm`)

**Role:** probabilistic **discriminative** dynamic latent-variable comparison.

**Implementation:** `src/plvm_baselines.py -> PDTMBaseline`.

The model uses a recurrent variational latent state and a nonlinear dynamic prior, but unlike generative PLVM baselines it does not reconstruct process variables. The predictive head models a Gaussian quality distribution and the auxiliary objective contains a discriminative Gaussian NLL plus the latent dynamic KL.

Loss:

```text
L = MSE_y + beta_KL KL[q(z_t|u_1:t)||p(z_t|z_{t-1})]
    + lambda_NLL NLL(y_t | z_t)
```

**Reference:** Y. Lu et al., *The probabilistic discriminative time-series model with latent variables and its application to industrial chemical process modeling*, Chemical Engineering Journal, 2021, 423:130298, DOI 10.1016/j.cej.2021.130298.

---

## 6. DBPSFA (`dbpsfa`)

**Role:** closest baseline to the proposed method's **slow-dynamics** motivation.

**Implementation:** `src/plvm_baselines.py -> DBPSFABaseline`.

The implementation combines nonlinear variational latent feature extraction, a process reconstruction term, a learnable input relevance gate, and an explicit slowness prior on consecutive latent means.

Loss:

```text
L = MSE_y + lambda_x MSE(u_hat,u)
    + beta_KL KL[q(z|u)||N(0,I)]
    + lambda_slow ||mu_z,t - mu_z,t-1||^2
```

**Reference:** C. Jiang et al., *Deep Bayesian Slow Feature Extraction With Application to Industrial Inferential Modeling*, IEEE TII, 2023, 19(1):40-51, DOI 10.1109/TII.2021.3129888.

---

## 7. DMVAER (`dmvaer`)

**Role:** deep dynamic **mixture** probabilistic latent-variable baseline, useful for comparing the proposed continuous fast/slow decomposition against a mode-aware probabilistic latent decomposition.

**Implementation:** `src/plvm_baselines.py -> DMVAERBaseline`.

The model contains:

```text
q(c | u_1:T)                     categorical mode posterior
q(z_s | u_1:T, c)                component-specific global latent
q(z_t | u_t, z_s, z_<t)          local dynamic latent
p(z_t | z_s, z_<t)               dynamic prior
p(u_t | z_t), p(y_t | z_t)       reconstruction/regression decoders
```

Loss combines process reconstruction, local/global latent KL and categorical mixture regularization, in addition to quality prediction.

**Reference:** L. Yao et al., *Semi-Supervised Deep Dynamic Probabilistic Latent Variable Model for Multimode Process Soft Sensor Application*, IEEE TII, 2023, 19(4):6056-6068, DOI 10.1109/TII.2022.3183211.

Architecture cross-check: YuAn-06/Industrial-Time-Series-Soft-Sensor (InduTS-SS), Apache-2.0.

---

## Recommended paper-facing comparison table

Use the following order:

```text
DPLVM
NPLVR
PDTM
DBPSFA
DMVAER
NDPLVM
OC-NDPLVM
Proposed TS-HC-OC-NDPLVM
```

This produces a coherent progression:

```text
linear PLVM
→ nonlinear PLVM
→ dynamic/discriminative PLVM
→ slow-feature PLVM
→ mixture dynamic PLVM
→ nonlinear dynamic PLVM
→ OC-NDPLVM
→ proposed fast/slow + jump + Hamiltonian-consistent OC model
```

Generic GRU/LSTM/TCN/Transformer baselines are retained only as **optional supplementary references** and are launched by `scripts/run_auxiliary_baselines.sh`; they are no longer the main comparison suite.

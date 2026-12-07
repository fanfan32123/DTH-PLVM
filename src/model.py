from __future__ import annotations
from dataclasses import dataclass
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def mlp(in_dim, hidden, out_dim, depth=2, layer_norm=False):
    """Utility kept for the package's non-OC comparison baselines."""
    layers = []
    d = in_dim
    for _ in range(depth):
        layers += [nn.Linear(d, hidden), nn.ReLU()]
        if layer_norm:
            layers.append(nn.LayerNorm(hidden))
        d = hidden
    layers.append(nn.Linear(d, out_dim))
    return nn.Sequential(*layers)


@dataclass
class ModelFlags:
    """The three method extensions used by the proposed model."""
    use_slow: bool = True
    use_jump: bool = True
    use_hamiltonian: bool = True


class PlanarFlow(nn.Module):
    """Exact transition primitive copied from the uploaded OC-NDPLVM code."""
    def __init__(self):
        super().__init__()
        self.w_mu = nn.Parameter(torch.randn(1, 1))
        self.b_mu = nn.Parameter(torch.randn(1))
        self.u_mu = nn.Parameter(torch.randn(1, 1))
        self.w_sigma = nn.Parameter(torch.randn(1, 1))
        self.b_sigma = nn.Parameter(torch.randn(1))
        self.u_sigma = nn.Parameter(torch.randn(1, 1))

    def forward(self, z):
        lin_mu = torch.matmul(z, self.w_mu) + self.b_mu
        h_mu = torch.tanh(lin_mu)
        mu_term = z + torch.matmul(h_mu, self.u_mu.t())

        lin_sigma = torch.matmul(z, self.w_sigma) + self.b_sigma
        h_sigma = torch.tanh(lin_sigma)
        sigma_term = z + torch.matmul(h_sigma, self.u_sigma.t())
        sigma_term = torch.tanh(sigma_term) * 0.5
        return torch.stack([mu_term, sigma_term], dim=1)


class TransitionModel(nn.Module):
    """Exact uploaded fast transition. Extensions are added outside this module."""
    def __init__(self, transition_dim: int, feature_dim: int):
        super().__init__()
        self.transition_dim_n = int(transition_dim)
        self.feature_dim = int(feature_dim)
        self.transition_network = []
        for i in range(transition_dim):
            layer = PlanarFlow()
            self.transition_network.append(layer)
            self.add_module(f"plannar_transition_at_{i + 1}", layer)
        self.feature_projection = nn.Linear(feature_dim, transition_dim)
        self.transition_dim = list(range(transition_dim))

    def forward(self, mu_past, sigma_past, covariate_feature):
        mu_and_sigma_list = torch.cat(
            [self.transition_network[x](mu_past[:, x:x + 1]) for x in self.transition_dim],
            dim=-1,
        )
        mu_future_term = mu_and_sigma_list[:, 0, :]
        mu_future = mu_future_term + self.feature_projection(covariate_feature) + mu_past
        sigma_future_coefficient = mu_and_sigma_list[:, 1, :]
        sigma_future = 2 * sigma_future_coefficient * sigma_past + sigma_past + 1.0
        return mu_future, sigma_future


class AnchoredOCNDPLVM(nn.Module):
    """Uploaded OC-NDPLVM backbone plus Slow, Jump and Hamiltonian extensions.

    The H=1 V2 redesign keeps the original OC-NDPLVM backbone intact and constrains
    how the two-time-scale/jump information is coupled to the current soft-sensor
    estimate:

      1) Slow input is an EMA low-frequency process context.  The slow latent is
         persistent inside each condition and evolves on an explicit slower time
         scale ``slow_time_scale``.
      2) Slow state modulates the fast prior by bounded gain-and-bias (FiLM-like)
         modulation, multiplied by a learned scalar slow-drift gate.
      3) Compensated Poisson jump remains zero-mean.  Its intensity is driven by
         the pre-jump slow state and the current process innovation relative to the
         low-frequency baseline, with a weak activity sparsity regularizer.
      4) The original mean-only output remains as the base observation model.  A
         bounded Taylor-style second-order correction is explicitly proportional
         to the *added* Slow/Jump covariance; it vanishes exactly when that added
         covariance is zero.
      5) Hamiltonian control remains nu* = -L^T grad_z V.

    Base reproduction (all flags False) is unchanged by construction.
    """
    supports_persistent_filter = False
    original_oc_objective = True

    def __init__(
        self,
        input_dim: int,
        z_dim: int = 4,
        control_dim: int = 4,
        rnn_dim: int = 4,
        rnn_layers: int = 2,
        c_dim: int = 4,
        hidden: int = 32,
        dt: float = 1.0,
        flags: ModelFlags | None = None,
        jump_lambda_max: float = 0.20,
        slow_alpha_max: float = 0.20,
        slow_feature_scale: float = 1.50,
        slow_state_bound: float = 3.0,
        slow_forcing_max: float = 0.15,
        slow_correction_bound: float = 0.10,
        slow_variance_scale: float = 0.25,
        slow_correction_reg_weight: float = 5e-4,
        slow_correction_ratio_target: float = 0.05,
        moment_loading_init: float = 0.50,
        jump_log_scale_init: float = -2.0,
        slow_ema_rate: float = 0.01,
        slow_time_scale: float = 0.10,
        slow_gamma_scale: float = 0.05,
        slow_beta_scale: float = 0.05,
        moment_output_scale: float = 1.0,
        moment_curvature_max: float = 0.50,
        moment_correction_max: float = 0.20,
        observation_curvature_max: float = 0.10,
        use_quadratic_observation: bool = False,
        slow_gate_bias_init: float = -2.50,
        jump_intensity_bias_init: float = -2.5,
        jump_sparsity_weight: float = 2e-4,
        use_slow_gate: bool = True,
        use_moment_correction: bool = True,
        use_jump_innovation: bool = True,
        use_jump_sparsity: bool = True,
    ):
        super().__init__()
        self.input_dim = int(input_dim)
        self.z_dim = int(z_dim)
        self.control_dim = int(control_dim)
        self.rnn_dim = int(rnn_dim)
        self.rnn_layers = int(rnn_layers)
        self.c_dim = int(c_dim)
        self.hidden = int(hidden)
        self.dt = float(dt)
        self.flags = flags or ModelFlags(False, False, False)
        self.requires_persistent_slow = bool(self.flags.use_slow)
        # Jump needs the same condition-level low-frequency process baseline as Full.
        self.requires_persistent_context = bool(self.flags.use_slow or self.flags.use_jump)
        # All TTS ablations use one matched chronological optimizer/evaluation protocol.
        # The legacy OC-NDPLVM remains on its original rolling-window path.
        self.requires_chronological_training = False
        self.jump_lambda_max = float(jump_lambda_max)
        self.slow_alpha_max = float(slow_alpha_max)
        self.slow_feature_scale = float(slow_feature_scale)
        self.slow_state_bound = float(slow_state_bound)
        self.slow_forcing_max = float(slow_forcing_max)
        self.slow_correction_bound = float(slow_correction_bound)
        self.slow_variance_scale = float(slow_variance_scale)
        self.slow_correction_reg_weight = float(slow_correction_reg_weight)
        self.slow_correction_ratio_target = float(slow_correction_ratio_target)
        self.moment_loading_init = float(moment_loading_init)
        self.jump_log_scale_init = float(jump_log_scale_init)
        self.slow_ema_rate = float(slow_ema_rate)
        self.slow_time_scale = float(slow_time_scale)
        self.slow_gamma_scale = float(slow_gamma_scale)
        self.slow_beta_scale = float(slow_beta_scale)
        self.moment_output_scale = float(moment_output_scale)
        self.moment_curvature_max = float(moment_curvature_max)
        self.moment_correction_max = float(moment_correction_max)
        self.observation_curvature_max = float(observation_curvature_max)
        self.use_quadratic_observation = bool(use_quadratic_observation)
        self.slow_gate_bias_init = float(slow_gate_bias_init)
        self.jump_intensity_bias_init = float(jump_intensity_bias_init)
        self.jump_sparsity_weight = float(jump_sparsity_weight)
        self.use_slow_gate = bool(use_slow_gate)
        self.use_moment_correction = bool(use_moment_correction)
        self.use_jump_innovation = bool(use_jump_innovation)
        self.use_jump_sparsity = bool(use_jump_sparsity)

        if self.slow_feature_scale <= 0:
            raise ValueError('slow_feature_scale must be > 0')
        if self.slow_state_bound <= 0:
            raise ValueError('slow_state_bound must be > 0')
        if self.slow_forcing_max <= 0:
            raise ValueError('slow_forcing_max must be > 0')
        if self.slow_correction_bound <= 0:
            raise ValueError('slow_correction_bound must be > 0')
        if not (0.0 <= self.slow_variance_scale <= 1.0):
            raise ValueError('slow_variance_scale must be in [0,1]')
        if self.slow_correction_reg_weight < 0:
            raise ValueError('slow_correction_reg_weight must be >= 0')
        if self.slow_correction_ratio_target < 0:
            raise ValueError('slow_correction_ratio_target must be >= 0')
        if not (0.0 < self.slow_ema_rate <= 1.0):
            raise ValueError('slow_ema_rate must be in (0, 1]')
        if not (0.0 < self.slow_time_scale <= 1.0):
            raise ValueError('slow_time_scale must be in (0, 1]')
        if self.slow_gamma_scale < 0 or self.slow_beta_scale < 0:
            raise ValueError('slow modulation scales must be >= 0')
        if self.moment_output_scale < 0:
            raise ValueError('moment_output_scale must be >= 0')
        if self.moment_curvature_max < 0 or self.moment_correction_max <= 0:
            raise ValueError('moment curvature/correction bounds must be valid')
        if self.observation_curvature_max < 0:
            raise ValueError('observation_curvature_max must be >= 0')
        if self.jump_sparsity_weight < 0:
            raise ValueError('jump_sparsity_weight must be >= 0')

        # ---------------- Exact uploaded OC-NDPLVM backbone ----------------
        self.rnn_network = nn.GRU(
            input_size=input_dim,
            hidden_size=rnn_dim,
            num_layers=rnn_layers,
            batch_first=True,
        )
        self.control_network = nn.Sequential(
            nn.Linear(1, control_dim),
            nn.Tanh(),
            nn.Linear(control_dim, z_dim * 2),
        )
        self.control_network_mu = nn.Sequential(nn.Linear(z_dim, z_dim))
        self.control_network_var = nn.Sequential(nn.Linear(z_dim, z_dim))
        self.transition_network = TransitionModel(transition_dim=z_dim, feature_dim=rnn_dim)
        # Keep the uploaded linear observation head exactly as the base term.
        self.output_network = nn.Sequential(nn.Linear(z_dim, 1))

        # ---------------- Idea 1: slow latent ----------------
        if self.flags.use_slow:
            # One projection produces bounded gain and bias for fast-state modulation.
            self.slow_feature_projection = nn.Linear(c_dim, 2 * z_dim, bias=True)
            # Exact zero-effect initialization: enabling Slow starts from the same
            # fast prior as the matched no-Slow model. Gradients can then open the
            # residual path only when validation data supports it.
            nn.init.zeros_(self.slow_feature_projection.weight)
            nn.init.zeros_(self.slow_feature_projection.bias)
            # alpha = slow_alpha_max * sigmoid(0) = 0.10 by default; with
            # slow_time_scale=0.10 this gives a genuinely slow but stable memory.
            self.alpha_raw = nn.Parameter(torch.zeros(c_dim))
            self.slow_u = nn.Linear(input_dim, c_dim, bias=False)
            nn.init.normal_(self.slow_u.weight, mean=0.0, std=2e-3)
            self.slow_diff = nn.Sequential(
                nn.Linear(c_dim, hidden), nn.Tanh(), nn.Linear(hidden, c_dim)
            )
            with torch.no_grad():
                self.slow_diff[-1].weight.normal_(0.0, 1e-3)
                self.slow_diff[-1].bias.fill_(-4.0)
            # Scalar gate: slow modulation should be selective, not permanently on.
            # Input = [slow features, log(1 + slow drift score)].
            self.slow_gate_network = nn.Linear(c_dim + 1, 1, bias=True)
            with torch.no_grad():
                self.slow_gate_network.weight.zero_()
                self.slow_gate_network.weight[0, -1] = 1.0
                self.slow_gate_network.bias.fill_(self.slow_gate_bias_init)

        # Transparent covariance loading:
        # diag(G Sigma_c G^T) = (G⊙G) diag(Sigma_c), under diagonal Sigma_c.
        if self.flags.use_slow or self.flags.use_jump:
            self.moment_loading = nn.Parameter(
                torch.full((z_dim, c_dim), self.moment_loading_init)
            )

        # Matched TTS models use a small quadratic observation term.  This is not a
        # fourth proposed innovation; it is a mathematically explicit observation
        # parameterization shared by every TTS ablation.  It gives an exact moment
        # identity E[g(z)] for diagonal Gaussian moments, so Slow/Jump covariance can
        # influence an H=1 point estimate without an ad-hoc learned curvature head.
        # LegacyOCNDPLVM keeps this disabled and therefore remains source-faithful.
        if self.use_quadratic_observation:
            self.observation_curvature_raw = nn.Parameter(torch.zeros(z_dim))

        # ---------------- Idea 2: compensated jump ----------------
        if self.flags.use_jump:
            # lambda = lambda(c_{t^-}, process innovation).  Jump-only uses c=0
            # and the same condition-persistent EMA innovation used by Full.
            self.jump_intensity = nn.Linear(c_dim + input_dim, 1)
            with torch.no_grad():
                self.jump_intensity.weight.zero_()
                self.jump_intensity.bias.fill_(self.jump_intensity_bias_init)
            self.jump_log_scale = nn.Parameter(
                torch.full((c_dim,), self.jump_log_scale_init)
            )

        # ---------------- Idea 3: Hamiltonian-consistent control ----------------
        if self.flags.use_hamiltonian:
            # IMPORTANT FOR FAIR ABLATION:
            # Hamiltonian uses exactly the same context whether Slow is enabled or not.
            # Slow acts only through the fast prior, so H -> Slow+H changes ONE mechanism.
            #
            # Convex-in-z value function:
            # V(z,xi) = a(xi) + q(xi)^T z + 0.5 z^T P z,  P = R R^T + eps I.
            # xi = [y_or_yhat, log(1+Var(z^-))].
            value_context_in = 1 + z_dim
            self.value_context_network = nn.Sequential(
                nn.Linear(value_context_in, hidden), nn.Tanh(),
                nn.Linear(hidden, hidden), nn.Tanh(),
                nn.Linear(hidden, z_dim + 1),
            )
            with torch.no_grad():
                self.value_context_network[-1].weight.normal_(0.0, 1e-3)
                self.value_context_network[-1].bias.zero_()
            self.value_cholesky_raw = nn.Parameter(torch.zeros(z_dim, z_dim))
            with torch.no_grad():
                self.value_cholesky_raw.diagonal().fill_(0.0)
            l0 = 1.35
            inv_softplus = math.log(math.exp(l0) - 1.0)
            self.fast_diffusion_raw = nn.Parameter(torch.full((z_dim,), inv_softplus))

        self.baseline_family = (
            'OC-NDPLVM anchored to uploaded reproduction code'
            if not any((self.flags.use_slow, self.flags.use_jump, self.flags.use_hamiltonian))
            else 'H=1 constrained-moment gated-Slow sparse-Jump Hamiltonian OC-NDPLVM'
        )
        active = []
        if self.flags.use_slow:
            active.append('low-frequency gated persistent slow modulation')
        if self.flags.use_jump:
            active.append('sparse innovation-driven compensated jump moment')
        if self.flags.use_hamiltonian:
            active.append('Hamiltonian-consistent control')
        self.fidelity_note = 'uploaded OC-NDPLVM backbone' + ((' + ' + ' + '.join(active)) if active else '')

    def parameter_groups(self):
        """Separate fast, Slow, Jump, and Hamiltonian optimizer groups.

        Slow is intentionally optimized on the slower learning rate without
        slowing the already-useful Jump intensity/scale branch.
        """
        fast, slow, jump, value = [], [], [], []
        slow_prefix = (
            'slow_feature_projection', 'alpha_raw', 'slow_u', 'slow_diff',
            'slow_gate_network',
        )
        jump_prefix = ('jump_intensity', 'jump_log_scale')
        for name, p in self.named_parameters():
            if not p.requires_grad:
                continue
            if name.startswith(slow_prefix):
                slow.append(p)
            elif name.startswith(jump_prefix):
                jump.append(p)
            elif name.startswith(('value_context_network', 'value_cholesky_raw', 'fast_diffusion_raw')):
                value.append(p)
            elif name.startswith('moment_loading'):
                # Shared covariance bridge: in Full it is more important not to
                # cripple Jump, so use the Jump learning rate when Jump exists.
                (jump if self.flags.use_jump else slow).append(p)
            else:
                fast.append(p)
        return fast, slow, jump, value

    @staticmethod
    def _update_state(mu_prior, var_prior, mu_posterior, var_posterior):
        # Exact uploaded precision-fusion implementation.
        eps = 1e-6
        sum_temp = var_posterior + var_prior + eps
        denominator = (var_prior * var_posterior) / sum_temp + eps
        weight_prior = var_posterior / sum_temp
        weight_posterior = var_prior / sum_temp
        mu_weighted = weight_prior * mu_prior + weight_posterior * mu_posterior
        return mu_weighted, denominator

    # ------------------------------------------------------------------
    # Slow / Jump moments
    # ------------------------------------------------------------------
    def _init_slow(self, batch, device, dtype):
        # Keep one common context-state structure for every TTS ablation.
        # With Slow disabled, c and continuous Slow covariance are neutral zeros;
        # the process EMA can still persist for Jump-only / no-Slow variants.
        c = torch.zeros(batch, self.c_dim, device=device, dtype=dtype)
        cv_cont = (
            torch.full_like(c, 1e-4)
            if self.flags.use_slow else torch.zeros_like(c)
        )
        cv_jump = torch.zeros_like(c)
        u_ema = torch.zeros(batch, self.input_dim, device=device, dtype=dtype)
        return c, cv_cont, cv_jump, u_ema

    def _jump_moment(self, c, innovation=None):
        if innovation is None:
            innovation = c.new_zeros(c.shape[0], self.input_dim)
        if not self.flags.use_jump:
            lam = c.new_zeros(c.shape[0], 1)
            jvar = c.new_zeros(c.shape[0], self.c_dim)
            return lam, jvar
        if innovation.shape[-1] != self.input_dim:
            raise ValueError('innovation must have shape [B,input_dim]')
        innovation_for_lambda = innovation if self.use_jump_innovation else torch.zeros_like(innovation)
        intensity_input = torch.cat([self._slow_features(c) if self.flags.use_slow else torch.zeros_like(c), innovation_for_lambda], dim=-1)
        lam = self.jump_lambda_max * torch.sigmoid(self.jump_intensity(intensity_input))
        jump_scale = F.softplus(self.jump_log_scale) + 1e-6
        # Compensated jump: E[Delta c_jump] = 0.  Only the second moment propagates.
        jvar = lam * jump_scale.pow(2).unsqueeze(0) * self.dt
        return lam, jvar

    def _slow_step(self, state, u):
        c, cv_cont, cv_jump, u_ema = state
        innovation = u - u_ema
        u_ema_next = (1.0 - self.slow_ema_rate) * u_ema + self.slow_ema_rate * u

        # No Slow latent: keep c neutral, but preserve the same condition-level EMA
        # semantics for Jump-only / no-Slow as in Full.
        if not self.flags.use_slow:
            lam, jvar = self._jump_moment(c, innovation)
            cv_jump_next = jvar if self.flags.use_jump else torch.zeros_like(c)
            return (c, torch.zeros_like(c), cv_jump_next, u_ema_next), lam, jvar

        eps_s = self.slow_time_scale
        alpha = self.slow_alpha_max * torch.sigmoid(self.alpha_raw) + 1e-6
        # The low-frequency process forcing is bounded. This prevents the slow
        # latent from becoming an uncontrolled integrator while preserving the
        # mean-reverting SDE interpretation.
        forcing = self.slow_forcing_max * torch.tanh(self.slow_u(u_ema_next))
        drift = -alpha * c + forcing
        c_raw = c + (self.dt * eps_s) * drift
        # Project the numerical slow state to a physically stable bounded domain.
        # The theoretical mean-reverting drift is retained; this projection prevents
        # optimizer-driven scale explosions (e.g. |c| >> 10^2) from contaminating
        # Fast/Jump pathways.
        c_next = self.slow_state_bound * torch.tanh(c_raw / self.slow_state_bound)

        b = F.softplus(self.slow_diff(self._slow_features(c))) + 1e-6
        fdiag2 = (1.0 - self.dt * eps_s * alpha).pow(2).unsqueeze(0)
        cv_cont_next = fdiag2 * cv_cont + b.pow(2) * self.dt * eps_s
        lam, jvar = self._jump_moment(c, innovation)
        cv_jump_next = fdiag2 * cv_jump + jvar

        cv_cont_next = torch.clamp(cv_cont_next, min=0.0, max=1e6)
        cv_jump_next = torch.clamp(cv_jump_next, min=0.0, max=1e6)
        return (c_next, cv_cont_next, cv_jump_next, u_ema_next), lam, jvar

    def _slow_context(self, state):
        c, cv_cont, cv_jump, _u_ema = state
        if not self.flags.use_slow:
            return c.new_zeros(c.shape[0], 0)
        total_cv = cv_cont + cv_jump
        return torch.cat([c, torch.log1p(torch.clamp(total_cv, min=0.0, max=1e6))], dim=-1)

    def _slow_features(self, c):
        if not self.flags.use_slow:
            return c.new_zeros(c.shape[0], 0)
        return torch.tanh(c / self.slow_feature_scale)

    def _slow_drift_score(self, c, u_ema):
        """Magnitude of the deterministic slow-state increment used by the gate."""
        if not self.flags.use_slow:
            return c.new_zeros(c.shape[0], 1)
        alpha = self.slow_alpha_max * torch.sigmoid(self.alpha_raw) + 1e-6
        forcing = self.slow_forcing_max * torch.tanh(self.slow_u(u_ema))
        drift = -alpha * c + forcing
        delta = (self.dt * self.slow_time_scale) * drift
        return delta.norm(dim=-1, keepdim=True) / math.sqrt(max(self.c_dim, 1))

    def _slow_modulate(self, mu_prior_base, c, u_ema):
        """Bounded condition modulation activated selectively by a slow-drift gate."""
        if not self.flags.use_slow:
            zeros = torch.zeros_like(mu_prior_base)
            ones = torch.ones_like(mu_prior_base)
            return mu_prior_base, zeros, ones, zeros, mu_prior_base.new_zeros(mu_prior_base.shape[0], 1), mu_prior_base.new_zeros(mu_prior_base.shape[0], 1)
        slow_features = self._slow_features(c)
        gamma_raw, beta_raw = self.slow_feature_projection(slow_features).chunk(2, dim=-1)
        gamma = 1.0 + self.slow_gamma_scale * torch.tanh(gamma_raw)
        beta = self.slow_beta_scale * torch.tanh(beta_raw)
        ungated_correction = (gamma - 1.0) * mu_prior_base + beta
        # Element-wise residual budget: Slow can correct the fast prior, but cannot
        # overwrite it in one step. This directly targets the systematic bias seen
        # in the previous Full runs.
        bounded_correction = self.slow_correction_bound * torch.tanh(
            ungated_correction / self.slow_correction_bound
        )
        drift_score = self._slow_drift_score(c, u_ema)
        if self.use_slow_gate:
            gate_in = torch.cat([slow_features, torch.log1p(torch.clamp(drift_score, min=0.0))], dim=-1)
            gate = torch.sigmoid(self.slow_gate_network(gate_in))
        else:
            gate = mu_prior_base.new_ones(mu_prior_base.shape[0], 1)
        correction = gate * bounded_correction
        mu_prior = mu_prior_base + correction
        return mu_prior, correction, gamma, beta, gate, drift_score

    def _variance_map(self, cv):
        if not (self.flags.use_slow or self.flags.use_jump):
            return cv.new_zeros(cv.shape[0], self.z_dim)
        return F.linear(cv, self.moment_loading.pow(2))

    def _observation_curvature(self, ref):
        if not self.use_quadratic_observation:
            return ref.new_zeros(self.z_dim)
        return self.observation_curvature_max * torch.tanh(self.observation_curvature_raw)

    def _predict_output(self, mu_prior, var_prior, slow_var_correction, jump_var_correction):
        """Exact first two-moment prediction for the matched quadratic decoder.

        g(z)=Wz+b+0.5*sum_i kappa_i z_i^2 gives
        E[g(z)] = W mu+b+0.5*sum_i kappa_i(mu_i^2+Var_i).
        Hence a compensated zero-mean jump can influence the predictive mean only
        through a real nonlinear observation curvature, not through an invented
        free residual network.  Legacy mode has kappa=0 and reduces to W mu+b.
        """
        base_linear = self.output_network(mu_prior)
        kappa = self._observation_curvature(mu_prior)
        if not self.use_quadratic_observation:
            zeros = torch.zeros_like(base_linear)
            return base_linear, zeros, mu_prior.new_zeros(mu_prior.shape)
        if self.use_moment_correction:
            second_moment = mu_prior.pow(2) + torch.clamp(var_prior, min=0.0, max=1e6)
        else:
            # Mechanism ablation: plug-in decoder g(E[z]) with no covariance correction.
            second_moment = mu_prior.pow(2)
        quadratic = 0.5 * (kappa.unsqueeze(0) * second_moment).sum(dim=-1, keepdim=True)
        # Diagnostic isolates the portion attributable to the added Slow/Jump variance.
        added_var = torch.clamp(slow_var_correction + jump_var_correction, min=0.0, max=1e6)
        added_moment = (
            0.5 * (kappa.unsqueeze(0) * added_var).sum(dim=-1, keepdim=True)
            if self.use_moment_correction else torch.zeros_like(base_linear)
        )
        return base_linear + quadratic, added_moment, kappa.unsqueeze(0).expand_as(mu_prior)

    def auxiliary_loss(self, pu, py, fu, fy, pred, diag):
        """Weak structural regularizer; no synthetic labels or added noise."""
        out = {}
        if self.flags.use_jump and self.use_jump_sparsity and self.jump_sparsity_weight > 0:
            lam = diag.get('jump_lambda_seq')
            if lam is not None and torch.is_tensor(lam) and lam.numel():
                normalized_activity = lam / max(self.jump_lambda_max, 1e-8)
                out['jump_sparsity'] = self.jump_sparsity_weight * normalized_activity.mean()
        if self.flags.use_slow and self.slow_correction_reg_weight > 0:
            ratio = diag.get('slow_to_base_ratio_seq')
            if ratio is not None and torch.is_tensor(ratio) and ratio.numel():
                excess = F.relu(ratio - self.slow_correction_ratio_target)
                out['slow_correction_budget'] = self.slow_correction_reg_weight * excess.pow(2).mean()
        return out

    # Public wrappers used by the trainer for persistent Slow.
    def init_slow_state(self, batch, device, dtype):
        return self._init_slow(batch, device, dtype)

    def slow_step(self, state, u):
        return self._slow_step(state, u)

    def slow_context(self, state):
        return self._slow_context(state)

    def slow_state_aux(self, state, lam, jvar, innovation=None):
        c, cv_cont, cv_jump, u_ema = state
        if innovation is None:
            innovation = torch.zeros_like(u_ema)
        return {
            'slow_cont_var': cv_cont,
            'slow_jump_var': cv_jump,
            'slow_input_ema': u_ema,
            'jump_innovation': innovation,
            'jump_lambda': lam,
            'jump_var': jvar,
        }

    # ------------------------------------------------------------------
    # Hamiltonian: validated implementation retained
    # ------------------------------------------------------------------
    def _value_psd_matrix(self):
        raw = torch.tril(self.value_cholesky_raw)
        diag = F.softplus(torch.diagonal(raw)) + 1e-4
        R = raw - torch.diag_embed(torch.diagonal(raw)) + torch.diag_embed(diag)
        eye = torch.eye(self.z_dim, device=R.device, dtype=R.dtype)
        return R @ R.transpose(-1, -2) + 1e-6 * eye

    def _hamiltonian_control(self, mu_prior, var_prior, slow_ctx, y, create_graph):
        with torch.enable_grad():
            z_for_v = mu_prior if mu_prior.requires_grad else mu_prior.detach().requires_grad_(True)
            # Deliberately no slow_ctx here. Slow must influence Hamiltonian only
            # indirectly through the already-modulated prior (mu_prior, var_prior).
            # This keeps H and Slow+H Hamiltonian architectures identical.
            context = [
                y,
                torch.log1p(torch.clamp(var_prior.detach(), min=1e-8, max=1e6)),
            ]
            xi = torch.cat(context, dim=-1)
            aq = self.value_context_network(xi)
            a = aq[:, :1]
            q = aq[:, 1:]
            P = self._value_psd_matrix()
            pz = z_for_v @ P.transpose(0, 1)
            V = (a.squeeze(-1) + (q * z_for_v).sum(dim=-1)
                 + 0.5 * (z_for_v * pz).sum(dim=-1))
            grad_v = torch.autograd.grad(
                V.sum(), z_for_v, create_graph=create_graph, retain_graph=create_graph
            )[0]
        # Diagonal diffusion L. For H=0.5||nu||^2 + p^T(f+L nu),
        # stationarity gives nu*=-L^T p.
        L = F.softplus(self.fast_diffusion_raw).unsqueeze(0) + 1e-6
        nu = -L * grad_v
        # nu is a drift control, not a latent-state mean.  The controlled one-step
        # candidate is z^- + dt * L nu before precision fusion.
        control_target = mu_prior + self.dt * L * nu
        return control_target, nu, V, grad_v, L.expand_as(mu_prior), P

    def _control_step(self, mu_prior, var_prior, slow_ctx, y, create_graph):
        raw_mu, raw_log_std = self.control_network(y).chunk(chunks=2, dim=-1)
        control_std = F.softplus(raw_log_std) + 1e-8
        P = None
        if self.flags.use_hamiltonian:
            control_mu, control_signal, V, grad_v, L, P = self._hamiltonian_control(
                mu_prior, var_prior, slow_ctx, y, create_graph=create_graph
            )
        else:
            control_mu = raw_mu - self.control_network_mu(mu_prior)
            control_signal = control_mu
            V = mu_prior.new_zeros(mu_prior.shape[0])
            grad_v = torch.zeros_like(mu_prior)
            L = torch.zeros_like(mu_prior)
        mu_post, var_post = self._update_state(
            mu_prior=mu_prior,
            var_prior=var_prior,
            mu_posterior=control_mu,
            var_posterior=control_std,
        )
        return mu_post, var_post, {
            'control_signal': control_signal,
            'control_mu': control_mu,
            'control_std': control_std,
            'value': V,
            'value_grad': grad_v,
            'L': L,
            'value_psd': P,
        }

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------
    def forward(self, past_input, past_label, future_input, slow_context_seq=None, slow_aux_seq=None):
        past_length = past_input.shape[1]
        future_length = future_input.shape[1]
        batch_size = past_input.shape[0]
        all_input = torch.cat([past_input, future_input], dim=1)

        rnn_start = torch.zeros(
            [self.rnn_layers, batch_size, self.rnn_dim],
            device=past_input.device,
            dtype=past_input.dtype,
        )
        covariate_feature, _ = self.rnn_network(all_input, rnn_start)
        mu_post = torch.zeros(batch_size, self.z_dim, device=past_input.device, dtype=past_input.dtype)
        var_post = torch.ones_like(mu_post)

        external_context = bool(
            (self.flags.use_slow or self.flags.use_jump)
            and slow_aux_seq is not None
        )
        if external_context:
            required = {'slow_cont_var_seq', 'slow_jump_var_seq', 'jump_lambda_seq', 'jump_var_seq'}
            if not required.issubset(slow_aux_seq):
                raise ValueError(f'slow_aux_seq must contain {sorted(required)} for persistent process context')
            if self.flags.use_slow:
                if (slow_context_seq is None or
                    slow_context_seq.shape[:2] != all_input.shape[:2] or
                    slow_context_seq.shape[-1] != 2 * self.c_dim):
                    raise ValueError('slow_context_seq must have shape [B,T,2*c_dim] matching the OC window')
            state = None
        elif self.flags.use_slow:
            state = self._init_slow(batch_size, past_input.device, past_input.dtype)
        else:
            state = None

        # Standalone-forward fallback only. Formal paper runs use persistent context.
        local_u_ema = all_input.new_zeros(batch_size, self.input_dim)

        output_prediction_list = []
        control_signal_list, control_mu_list, control_std_list = [], [], []
        jump_lambda_list, jump_var_list = [], []
        slow_mean_list, slow_var_list = [], []
        value_grad_norm_list, nu_norm_list, L_mean_list = [], [], []
        slow_context_norm_list, slow_correction_norm_list = [], []
        slow_gamma_deviation_norm_list, slow_beta_norm_list = [], []
        slow_gate_list, slow_drift_score_list = [], []
        moment_curvature_norm_list = []
        base_transition_norm_list, slow_to_base_ratio_list = [], []
        slow_var_correction_norm_list, slowvar_to_base_var_ratio_list = [], []
        jump_var_correction_norm_list, jump_to_base_var_ratio_list = [], []
        fast_var_list, moment_output_correction_list = [], []
        jump_innovation_norm_list, slow_input_ema_norm_list = [], []

        total_length = past_length + future_length
        for t in range(total_length):
            u_t = all_input[:, t, :]
            if external_context:
                if self.flags.use_slow:
                    slow_ctx = slow_context_seq[:, t, :]
                    c = slow_ctx[:, :self.c_dim]
                else:
                    slow_ctx = all_input.new_zeros(batch_size, 0)
                    c = all_input.new_zeros(batch_size, self.c_dim)
                cv_cont = slow_aux_seq['slow_cont_var_seq'][:, t, :]
                cv_jump = slow_aux_seq['slow_jump_var_seq'][:, t, :]
                lam = slow_aux_seq['jump_lambda_seq'][:, t, :]
                jvar = slow_aux_seq['jump_var_seq'][:, t, :]
                if 'jump_innovation_seq' in slow_aux_seq:
                    innovation = slow_aux_seq['jump_innovation_seq'][:, t, :]
                else:
                    innovation = u_t.new_zeros(batch_size, self.input_dim)
                if 'slow_input_ema_seq' in slow_aux_seq:
                    u_ema = slow_aux_seq['slow_input_ema_seq'][:, t, :]
                else:
                    u_ema = u_t.new_zeros(batch_size, self.input_dim)
            elif self.flags.use_slow:
                # Save pre-update baseline so innovation exactly matches _slow_step.
                pre_ema = state[3]
                innovation = u_t - pre_ema
                state, lam, jvar = self._slow_step(state, u_t)
                c, cv_cont, cv_jump, u_ema = state
                slow_ctx = self._slow_context(state)
            else:
                c = all_input.new_zeros(batch_size, self.c_dim)
                cv_cont = all_input.new_zeros(batch_size, self.c_dim)
                innovation = u_t - local_u_ema
                local_u_ema = (1.0 - self.slow_ema_rate) * local_u_ema + self.slow_ema_rate * u_t
                u_ema = local_u_ema
                lam, jvar = self._jump_moment(c, innovation)
                cv_jump = jvar if self.flags.use_jump else torch.zeros_like(c)
                slow_ctx = all_input.new_zeros(batch_size, 0)

            feature = covariate_feature[:, t, :]
            mu_prior_base, var_prior_base = self.transition_network(
                mu_past=mu_post,
                sigma_past=var_post,
                covariate_feature=feature,
            )

            # Slow mean -> bounded gain/bias modulation of fast prior mean.
            if self.flags.use_slow:
                slow_features = self._slow_features(c)
                mu_prior, slow_correction, slow_gamma, slow_beta, slow_gate, slow_drift_score = self._slow_modulate(mu_prior_base, c, u_ema)
            else:
                slow_features = mu_prior_base.new_zeros(batch_size, 0)
                slow_correction = torch.zeros_like(mu_prior_base)
                slow_gamma = torch.ones_like(mu_prior_base)
                slow_beta = torch.zeros_like(mu_prior_base)
                slow_gate = mu_prior_base.new_zeros(batch_size, 1)
                slow_drift_score = mu_prior_base.new_zeros(batch_size, 1)
                mu_prior = mu_prior_base

            # Slow diffusion covariance + compensated jump covariance -> fast prior variance.
            slow_var_correction = (
                self.slow_variance_scale * self._variance_map(cv_cont)
                if self.flags.use_slow else torch.zeros_like(var_prior_base)
            )
            jump_var_correction = self._variance_map(cv_jump) if self.flags.use_jump else torch.zeros_like(var_prior_base)
            var_prior = torch.clamp(
                var_prior_base + slow_var_correction + jump_var_correction,
                min=1e-8, max=1e6,
            )

            # H=1 moment-aware observation: no direct jump mean is introduced.
            y_pred, moment_output_correction, moment_curvature = self._predict_output(
                mu_prior, var_prior, slow_var_correction, jump_var_correction
            )
            output_prediction_list.append(y_pred)
            y_for_control = past_label[:, t, :] if t < past_length else y_pred
            mu_post, var_post, cdiag = self._control_step(
                mu_prior, var_prior, slow_ctx, y_for_control,
                create_graph=bool(self.training),
            )

            control_signal_list.append(cdiag['control_signal'])
            control_mu_list.append(cdiag['control_mu'])
            control_std_list.append(cdiag['control_std'])
            jump_lambda_list.append(lam)
            jump_var_list.append(jvar)
            slow_mean_list.append(c if self.flags.use_slow else torch.zeros_like(c))
            slow_var_list.append((cv_cont + cv_jump) if self.flags.use_slow else cv_jump)
            value_grad_norm_list.append(cdiag['value_grad'].norm(dim=-1, keepdim=True))
            nu_norm_list.append(cdiag['control_signal'].norm(dim=-1, keepdim=True))
            L_mean_list.append(cdiag['L'].mean(dim=-1, keepdim=True))
            slow_context_norm_list.append(
                slow_features.norm(dim=-1, keepdim=True) if slow_features.numel() else mu_prior.new_zeros(batch_size, 1)
            )
            slow_correction_norm_list.append(slow_correction.norm(dim=-1, keepdim=True))
            slow_gamma_deviation_norm_list.append((slow_gamma - 1.0).norm(dim=-1, keepdim=True))
            slow_beta_norm_list.append(slow_beta.norm(dim=-1, keepdim=True))
            slow_gate_list.append(slow_gate)
            slow_drift_score_list.append(slow_drift_score)
            moment_curvature_norm_list.append(moment_curvature.norm(dim=-1, keepdim=True))
            base_norm = mu_prior_base.norm(dim=-1, keepdim=True)
            base_transition_norm_list.append(base_norm)
            slow_to_base_ratio_list.append(slow_correction.norm(dim=-1, keepdim=True) / (base_norm + 1e-6))
            base_var_norm = var_prior_base.norm(dim=-1, keepdim=True)
            slow_var_correction_norm_list.append(slow_var_correction.norm(dim=-1, keepdim=True))
            slowvar_to_base_var_ratio_list.append(slow_var_correction.norm(dim=-1, keepdim=True) / (base_var_norm + 1e-6))
            jump_var_correction_norm_list.append(jump_var_correction.norm(dim=-1, keepdim=True))
            jump_to_base_var_ratio_list.append(jump_var_correction.norm(dim=-1, keepdim=True) / (base_var_norm + 1e-6))
            fast_var_list.append(var_prior)
            moment_output_correction_list.append(moment_output_correction.abs())
            jump_innovation_norm_list.append(innovation.norm(dim=-1, keepdim=True))
            slow_input_ema_norm_list.append(u_ema.norm(dim=-1, keepdim=True))

        output_prediction_sequence = torch.stack(output_prediction_list, dim=1)
        history_pred = output_prediction_sequence[:, :past_length, :]
        future_pred = output_prediction_sequence[:, past_length:, :]
        control_signal_seq = torch.stack(control_signal_list, dim=1)[:, 1:, :]
        control_mu_seq = torch.stack(control_mu_list, dim=1)[:, 1:, :]
        control_std_seq = torch.stack(control_std_list, dim=1)[:, 1:, :]

        diag = {
            'controls': control_signal_seq,
            'control_mu_for_loss': control_mu_seq,
            'control_std_for_loss': control_std_seq,
            'hamiltonian_control': self.flags.use_hamiltonian,
            'oc_total_length': total_length,
            'history_pred': history_pred,
            'jump_lambda_seq': torch.stack(jump_lambda_list, dim=1),
            'jump_var_seq': torch.stack(jump_var_list, dim=1),
            'slow_mean_seq': torch.stack(slow_mean_list, dim=1) if self.flags.use_slow else None,
            'slow_var_seq': torch.stack(slow_var_list, dim=1) if (self.flags.use_slow or self.flags.use_jump) else None,
            'fast_var_seq': torch.stack(fast_var_list, dim=1),
            'value_grad_norm_seq': torch.stack(value_grad_norm_list, dim=1),
            'control_norm_seq': torch.stack(nu_norm_list, dim=1),
            'L_mean_seq': torch.stack(L_mean_list, dim=1),
            'slow_context_norm_seq': torch.stack(slow_context_norm_list, dim=1),
            'slow_correction_norm_seq': torch.stack(slow_correction_norm_list, dim=1),
            'slow_gamma_deviation_norm_seq': torch.stack(slow_gamma_deviation_norm_list, dim=1),
            'slow_beta_norm_seq': torch.stack(slow_beta_norm_list, dim=1),
            'slow_gate_seq': torch.stack(slow_gate_list, dim=1),
            'slow_drift_score_seq': torch.stack(slow_drift_score_list, dim=1),
            'moment_curvature_norm_seq': torch.stack(moment_curvature_norm_list, dim=1),
            'base_transition_norm_seq': torch.stack(base_transition_norm_list, dim=1),
            'slow_to_base_ratio_seq': torch.stack(slow_to_base_ratio_list, dim=1),
            'slow_var_correction_norm_seq': torch.stack(slow_var_correction_norm_list, dim=1),
            'slowvar_to_base_var_ratio_seq': torch.stack(slowvar_to_base_var_ratio_list, dim=1),
            'jump_var_correction_norm_seq': torch.stack(jump_var_correction_norm_list, dim=1),
            'jump_to_base_var_ratio_seq': torch.stack(jump_to_base_var_ratio_list, dim=1),
            'moment_output_correction_seq': torch.stack(moment_output_correction_list, dim=1),
            'jump_innovation_norm_seq': torch.stack(jump_innovation_norm_list, dim=1),
            'slow_input_ema_norm_seq': torch.stack(slow_input_ema_norm_list, dim=1),
        }
        return future_pred, diag


class LegacyOCNDPLVM(AnchoredOCNDPLVM):
    """Faithful package implementation of the user's uploaded OC-NDPLVM code."""
    def __init__(self, input_dim, z_dim=4, hidden=32, control_dim=4, rnn_dim=4, rnn_layers=2):
        super().__init__(
            input_dim=input_dim,
            z_dim=z_dim,
            control_dim=control_dim,
            rnn_dim=rnn_dim,
            rnn_layers=rnn_layers,
            c_dim=4,
            hidden=hidden,
            flags=ModelFlags(False, False, False),
        )
        self.baseline_family = 'OC-NDPLVM'
        self.fidelity_note = 'architecture anchored directly to uploaded model_momentum.py/model_transition.py'


class TwoTimeScaleOCNDPLVM(AnchoredOCNDPLVM):
    """H=1 two-time-scale/jump/Hamiltonian extension on the uploaded backbone."""
    def __init__(
        self,
        input_dim,
        z_dim=4,
        c_dim=4,
        hidden=32,
        flags=None,
        jump_lambda_max=0.20,
        slow_alpha_max=0.20,
        slow_feature_scale=1.50,
        slow_state_bound=3.0,
        slow_forcing_max=0.15,
        slow_correction_bound=0.10,
        slow_variance_scale=0.25,
        slow_correction_reg_weight=5e-4,
        slow_correction_ratio_target=0.05,
        moment_loading_init=0.50,
        jump_log_scale_init=-2.0,
        slow_ema_rate=0.01,
        slow_time_scale=0.10,
        slow_gamma_scale=0.05,
        slow_beta_scale=0.05,
        moment_output_scale=1.0,
        moment_curvature_max=0.50,
        moment_correction_max=0.20,
        slow_gate_bias_init=-2.50,
        jump_intensity_bias_init=-2.5,
        jump_sparsity_weight=2e-4,
        use_slow_gate=True,
        use_moment_correction=True,
        use_jump_innovation=True,
        use_jump_sparsity=True,
        control_dim=4,
        rnn_dim=4,
        rnn_layers=2,
        **_ignored,
    ):
        super().__init__(
            input_dim=input_dim,
            z_dim=z_dim,
            control_dim=control_dim,
            rnn_dim=rnn_dim,
            rnn_layers=rnn_layers,
            c_dim=c_dim,
            hidden=hidden,
            flags=flags or ModelFlags(True, True, True),
            jump_lambda_max=jump_lambda_max,
            slow_alpha_max=slow_alpha_max,
            slow_feature_scale=slow_feature_scale,
            slow_state_bound=slow_state_bound,
            slow_forcing_max=slow_forcing_max,
            slow_correction_bound=slow_correction_bound,
            slow_variance_scale=slow_variance_scale,
            slow_correction_reg_weight=slow_correction_reg_weight,
            slow_correction_ratio_target=slow_correction_ratio_target,
            moment_loading_init=moment_loading_init,
            jump_log_scale_init=jump_log_scale_init,
            slow_ema_rate=slow_ema_rate,
            slow_time_scale=slow_time_scale,
            slow_gamma_scale=slow_gamma_scale,
            slow_beta_scale=slow_beta_scale,
            moment_output_scale=moment_output_scale,
            moment_curvature_max=moment_curvature_max,
            moment_correction_max=moment_correction_max,
            observation_curvature_max=0.10,
            use_quadratic_observation=True,
            slow_gate_bias_init=slow_gate_bias_init,
            jump_intensity_bias_init=jump_intensity_bias_init,
            jump_sparsity_weight=jump_sparsity_weight,
            use_slow_gate=use_slow_gate,
            use_moment_correction=use_moment_correction,
            use_jump_innovation=use_jump_innovation,
            use_jump_sparsity=use_jump_sparsity,
        )
        # Every proposed-model ablation, including matched base and Hamiltonian-only,
        # uses the same chronological protocol. LegacyOCNDPLVM is the only legacy-window baseline.
        self.requires_chronological_training = True
        if not any((self.flags.use_slow, self.flags.use_jump, self.flags.use_hamiltonian)):
            self.baseline_family = 'Matched TTS base on OC-NDPLVM backbone'
            self.fidelity_note = ('uploaded OC-NDPLVM backbone + shared quadratic observation; '
                                  'matched ablation baseline, not the external legacy reproduction')

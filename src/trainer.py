from __future__ import annotations
import math
from collections import deque
from typing import Dict

import numpy as np
import torch
import torch.nn.functional as F

from .metrics import regression_metrics, horizon_metrics, standard_error
from .data import ConditionSeries


class ExperimentTrainer:
    """Trainer that preserves the uploaded OC-NDPLVM fast-window backbone.

    For models WITHOUT the approved slow latent, the exact legacy rolling-window
    train/validation path is unchanged.

    For models WITH the approved slow latent, only the slow state is carried
    continuously along each condition.  The original GRU/PlanarFlow fast latent
    is still re-initialized inside every OC-NDPLVM window exactly as in the
    uploaded code.  Slow-state gradients are truncated every ``slow_tbptt``
    scored points, but the numerical slow state is never reset inside a
    condition.
    """

    def __init__(
        self,
        model,
        device,
        lr_fast=1e-3,
        lr_slow=2e-4,
        lr_jump=5e-4,
        lr_value=1e-3,
        beta=1e-3,
        history_recon=0.1,
        grad_clip=5.0,
        seed=2048,
    ):
        self.model = model.to(device)
        self.device = torch.device(device)
        self.beta = float(beta)
        self.hr = float(history_recon)
        self.grad_clip = float(grad_clip)
        self.lr_fast = float(lr_fast)
        self.lr_slow = float(lr_slow)
        self.lr_jump = float(lr_jump)
        self.lr_value = float(lr_value)
        self.seed = int(seed)
        self.opt = self._make_optimizer()

    def _group_specs(self):
        groups = self.model.parameter_groups()
        specs = []
        if len(groups) == 4:
            fast, slow, jump, value = groups
        else:
            fast, slow, value = groups
            jump = []
        if fast:
            specs.append({'params': fast, 'lr': self.lr_fast, 'name': 'fast'})
        if slow:
            specs.append({'params': slow, 'lr': self.lr_slow, 'name': 'slow'})
        if jump:
            specs.append({'params': jump, 'lr': self.lr_jump, 'name': 'jump'})
        if value:
            specs.append({'params': value, 'lr': self.lr_value, 'name': 'value'})
        return specs

    def _make_optimizer(self):
        return torch.optim.Adam(self._group_specs())

    def reset_optimizer(self):
        self.opt = self._make_optimizer()

    def snapshot_model_state(self):
        return {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()}

    def restore_model_state(self, state, reset_optimizer=True):
        self.model.load_state_dict(state, strict=True)
        if reset_optimizer:
            self.reset_optimizer()

    @staticmethod
    def _finite_tensor(name, x, context=''):
        if torch.is_tensor(x) and not torch.isfinite(x).all():
            finite = x[torch.isfinite(x)]
            max_abs = float(finite.abs().max().detach().cpu()) if finite.numel() else float('nan')
            raise FloatingPointError(f'non-finite tensor {name} ({context}); max_finite_abs={max_abs:.6e}')

    def _uses_slow(self):
        # Historical name retained for compatibility. This now selects the matched
        # chronological TTS protocol, not merely the presence of a Slow latent.
        if getattr(self.model, 'requires_chronological_training', False):
            return True
        if hasattr(self.model, 'requires_persistent_context'):
            return bool(self.model.requires_persistent_context)
        flags = getattr(self.model, 'flags', None)
        return bool(flags and (getattr(flags, 'use_slow', False) or getattr(flags, 'use_jump', False)))

    def _loss_from_tensors(self, pu, py, fu, fy, slow_context_seq=None, slow_aux_seq=None):
        # Only the proposed slow-state model accepts the slow-context keyword
        # arguments.  Legacy and comparison baselines keep their original
        # forward(past_u, past_y, future_u) interface.  Passing keyword args
        # with value None still raises TypeError for those models, so dispatch
        # explicitly instead of sending slow kwargs unconditionally.
        if slow_context_seq is None and slow_aux_seq is None:
            pred, diag = self.model(pu, py, fu)
        else:
            pred, diag = self.model(
                pu, py, fu,
                slow_context_seq=slow_context_seq,
                slow_aux_seq=slow_aux_seq,
            )
        self._finite_tensor('window_prediction', pred, 'window objective')
        pred_loss = F.mse_loss(pred, fy)

        # Exact uploaded OC-NDPLVM energy structure for legacy/base/no-Hamiltonian.
        # Hamiltonian variants replace only the quadratic control signal by nu.
        if getattr(self.model, 'original_oc_objective', False):
            total_len = int(diag.get('oc_total_length', pu.shape[1] + fu.shape[1]))
            if bool(diag.get('hamiltonian_control', False)):
                signal = diag.get('controls')
                ctrl_loss = (
                    (0.5 * signal.pow(2)).sum() / (signal.shape[0] * total_len)
                    if signal is not None and signal.numel() else pred_loss.new_tensor(0.0)
                )
            else:
                cm = diag.get('control_mu_for_loss')
                std = diag.get('control_std_for_loss')
                ctrl_loss = (
                    (cm.pow(2) + torch.log(std + 1e-8)).sum() / (cm.shape[0] * total_len)
                    if cm is not None and std is not None and cm.numel() else pred_loss.new_tensor(0.0)
                )
            hist_loss = pred_loss.new_tensor(0.0)
            loss = pred_loss + ctrl_loss
        else:
            ctr = diag.get('controls')
            ctrl_loss = ctr.pow(2).mean() if ctr is not None else pred_loss.new_tensor(0.0)
            hp = diag.get('history_pred')
            hist_loss = (
                F.mse_loss(hp, py)
                if hp is not None and hp.shape == py.shape
                else pred_loss.new_tensor(0.0)
            )
            loss = pred_loss + self.beta * ctrl_loss + self.hr * hist_loss

        aux_total = pred_loss.new_tensor(0.0)
        aux_log = {}
        if hasattr(self.model, 'auxiliary_loss'):
            aux = self.model.auxiliary_loss(pu, py, fu, fy, pred, diag)
            if isinstance(aux, dict):
                for k, v in aux.items():
                    if not torch.is_tensor(v):
                        v = pred_loss.new_tensor(float(v))
                    aux_total = aux_total + v
                    aux_log[f'aux_{k}'] = float(v.detach())
            elif aux is not None:
                if not torch.is_tensor(aux):
                    aux = pred_loss.new_tensor(float(aux))
                aux_total = aux_total + aux
                aux_log['aux'] = float(aux.detach())

        loss = loss + aux_total
        self._finite_tensor('window_loss', loss, 'window objective')
        return loss, {
            'loss': float(loss.detach()),
            'pred': float(pred_loss.detach()),
            'control': float(ctrl_loss.detach()),
            'hist': float(hist_loss.detach()),
            'aux_total': float(aux_total.detach()),
            **aux_log,
        }, diag

    def _loss(self, batch):
        pu, py, fu, fy = [x.to(self.device) for x in batch]
        loss, d, _ = self._loss_from_tensors(pu, py, fu, fy)
        return loss, d

    # ------------------------------------------------------------------
    # Exact legacy/base path (no slow state)
    # ------------------------------------------------------------------
    def train_epoch(self, loader):
        self.model.train()
        vals = []
        for batch in loader:
            self.opt.zero_grad(set_to_none=True)
            loss, d = self._loss(batch)
            loss.backward()
            grad = torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
            if not torch.isfinite(torch.as_tensor(grad)):
                raise FloatingPointError('non-finite gradient norm in window training')
            self.opt.step()
            vals.append(d)
        if not vals:
            return {}
        return {k: float(np.mean([x[k] for x in vals])) for k in vals[0]}

    @torch.no_grad()
    def eval_loader(self, loader):
        self.model.eval()
        sse, n = 0.0, 0
        for batch in loader:
            pu, py, fu, fy = [x.to(self.device) for x in batch]
            pred, _ = self.model(pu, py, fu)
            self._finite_tensor('validation_prediction', pred, 'window validation')
            sse += float((pred - fy).pow(2).sum().cpu())
            n += int(fy.numel())
        return sse / max(n, 1)

    def eval_condition_macro(self, valid_loaders: Dict[str, object]):
        by_condition = {name: self.eval_loader(loader) for name, loader in valid_loaders.items()}
        return float(np.mean(list(by_condition.values()))), by_condition

    # ------------------------------------------------------------------
    # Persistent Slow path. Fast OC-NDPLVM windows remain unchanged.
    # ------------------------------------------------------------------
    @staticmethod
    def _detach_state(state):
        return tuple(x.detach() for x in state)

    @staticmethod
    def _detach_deque(q, maxlen):
        return deque([x.detach() for x in q], maxlen=maxlen)

    @staticmethod
    def _prime_context_ema(state, u0):
        """Initialize the low-frequency process baseline from the first real point.

        Starting an EMA from zero creates a fake innovation at every condition
        boundary and can spuriously activate the Jump branch.
        """
        c, cv_cont, cv_jump, _ = state
        return (c, cv_cont, cv_jump, u0.detach().clone())

    def _new_condition_cursor(self, series: ConditionSeries, history: int, max_targets: int = 0):
        total_targets = max(0, len(series.u) - history)
        if max_targets > 0:
            total_targets = min(total_targets, int(max_targets))
        if total_targets <= 0:
            raise ValueError(f'{series.name}: not enough points for history={history}')
        stop_t = history + total_targets
        u = torch.as_tensor(series.u[:stop_t], dtype=torch.float32, device=self.device)
        y = torch.as_tensor(series.y[:stop_t], dtype=torch.float32, device=self.device)
        state = self.model.init_slow_state(1, self.device, u.dtype)
        state = self._prime_context_ema(state, u[0:1])
        return {
            'series': series, 'u': u, 'y': y, 'stop_t': stop_t,
            'state': state,
            't': 0,
            'ctx_q': deque(maxlen=history + 1),
            'lam_q': deque(maxlen=history + 1),
            'jv_q': deque(maxlen=history + 1),
            'cont_q': deque(maxlen=history + 1),
            'jump_state_q': deque(maxlen=history + 1),
            'ema_q': deque(maxlen=history + 1),
            'innov_q': deque(maxlen=history + 1),
        }

    def _reset_condition_cursor(self, cur, history):
        u = cur['u']
        cur['state'] = self.model.init_slow_state(1, self.device, u.dtype)
        cur['state'] = self._prime_context_ema(cur['state'], u[0:1])
        cur['t'] = 0
        for key in ['ctx_q','lam_q','jv_q','cont_q','jump_state_q','ema_q','innov_q']:
            cur[key] = deque(maxlen=history + 1)

    def _next_slow_chunk(self, cur, history: int, slow_tbptt: int):
        """Build one chronological TBPTT chunk for one condition.

        If the real condition end is reached, the next call starts a new pass
        from that condition's true beginning. The state is never reset inside a
        pass. This permits exact condition-balanced updates without cutting a
        long trajectory at artificial boundaries.
        """
        if cur['t'] >= cur['stop_t']:
            self._reset_condition_cursor(cur, history)

        u, y = cur['u'], cur['y']
        pu_buf=[]; py_buf=[]; fu_buf=[]; fy_buf=[]
        sc_buf=[]; lam_buf=[]; jv_buf=[]; cont_buf=[]; jump_state_buf=[]; ema_buf=[]; innov_buf=[]

        while cur['t'] < cur['stop_t'] and len(pu_buf) < slow_tbptt:
            t = cur['t']
            pre_ema = cur['state'][3]
            innovation = u[t:t+1] - pre_ema
            state, lam, jv = self.model.slow_step(cur['state'], u[t:t+1])
            cur['state'] = state
            ctx = self.model.slow_context(state)
            aux = self.model.slow_state_aux(state, lam, jv, innovation=innovation)
            self._finite_tensor('slow_state_mean', state[0], f'train condition={cur["series"].name} t={t}')
            self._finite_tensor('slow_cont_var', state[1], f'train condition={cur["series"].name} t={t}')
            self._finite_tensor('slow_jump_var', state[2], f'train condition={cur["series"].name} t={t}')
            self._finite_tensor('slow_input_ema', state[3], f'train condition={cur["series"].name} t={t}')
            self._finite_tensor('jump_innovation', innovation, f'train condition={cur["series"].name} t={t}')
            cur['ctx_q'].append(ctx)
            cur['lam_q'].append(lam)
            cur['jv_q'].append(jv)
            cur['cont_q'].append(aux['slow_cont_var'])
            cur['jump_state_q'].append(aux['slow_jump_var'])
            cur['ema_q'].append(aux['slow_input_ema'])
            cur['innov_q'].append(aux['jump_innovation'])
            cur['t'] += 1

            if t < history:
                continue
            pu_buf.append(u[t-history:t].unsqueeze(0))
            py_buf.append(y[t-history:t].unsqueeze(0))
            fu_buf.append(u[t:t+1].unsqueeze(0))
            fy_buf.append(y[t:t+1].unsqueeze(0))
            sc_buf.append(torch.cat(list(cur['ctx_q']), dim=0).unsqueeze(0))
            lam_buf.append(torch.cat(list(cur['lam_q']), dim=0).unsqueeze(0))
            jv_buf.append(torch.cat(list(cur['jv_q']), dim=0).unsqueeze(0))
            cont_buf.append(torch.cat(list(cur['cont_q']), dim=0).unsqueeze(0))
            jump_state_buf.append(torch.cat(list(cur['jump_state_q']), dim=0).unsqueeze(0))
            ema_buf.append(torch.cat(list(cur['ema_q']), dim=0).unsqueeze(0))
            innov_buf.append(torch.cat(list(cur['innov_q']), dim=0).unsqueeze(0))

        if not pu_buf:
            return None
        return (
            torch.cat(pu_buf,0), torch.cat(py_buf,0), torch.cat(fu_buf,0), torch.cat(fy_buf,0),
            torch.cat(sc_buf,0),
            {
                'jump_lambda_seq': torch.cat(lam_buf,0),
                'jump_var_seq': torch.cat(jv_buf,0),
                'slow_cont_var_seq': torch.cat(cont_buf,0),
                'slow_jump_var_seq': torch.cat(jump_state_buf,0),
                'slow_input_ema_seq': torch.cat(ema_buf,0),
                'jump_innovation_seq': torch.cat(innov_buf,0),
            }
        )

    def train_epoch_persistent_slow(
        self, conditions: Dict[str, ConditionSeries], history: int,
        slow_tbptt: int = 128, max_targets_per_condition: int = 0, epoch: int = 1,
    ):
        """Condition-balanced persistent-Slow training.

        Every known condition receives exactly the same number of optimizer
        chunks per epoch: the number required by the longest condition. Shorter
        conditions cycle only after reaching their true trajectory end. Within
        a pass the Slow state is continuous; at each TBPTT boundary the graph is
        detached but the numerical state value is retained.
        """
        if not self._uses_slow():
            raise RuntimeError('chronological TTS training requested outside matched TTS protocol')
        self.model.train()
        names = sorted(conditions)
        chunks_per = {}
        cursors = {}
        for name in names:
            n = max(0, len(conditions[name].u) - history)
            if max_targets_per_condition > 0:
                n = min(n, int(max_targets_per_condition))
            chunks_per[name] = int(math.ceil(n / float(slow_tbptt)))
            cursors[name] = self._new_condition_cursor(conditions[name], history, max_targets_per_condition)
        rounds = max(chunks_per.values())
        rng = np.random.RandomState(self.seed + int(epoch))
        sums = {'loss':0.0,'pred':0.0,'control':0.0,'hist':0.0,'aux_total':0.0,'aux_jump_sparsity':0.0}
        seen = 0
        updates_by_condition = {n:0 for n in names}

        for r in range(rounds):
            order = list(names)
            rng.shuffle(order)
            for name in order:
                cur = cursors[name]
                batch = self._next_slow_chunk(cur, history, slow_tbptt)
                if batch is None:
                    self._reset_condition_cursor(cur, history)
                    batch = self._next_slow_chunk(cur, history, slow_tbptt)
                pu, py, fu, fy, sc, auxseq = batch
                self.opt.zero_grad(set_to_none=True)
                loss, d, _ = self._loss_from_tensors(
                    pu, py, fu, fy, slow_context_seq=sc, slow_aux_seq=auxseq
                )
                loss.backward()
                grad = torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
                if not torch.isfinite(torch.as_tensor(grad)):
                    raise FloatingPointError(f'non-finite gradient norm in persistent Slow training ({name})')
                self.opt.step()
                bs = int(pu.shape[0])
                for k in sums:
                    sums[k] += float(d.get(k,0.0)) * bs
                seen += bs
                updates_by_condition[name] += 1
                # TBPTT graph truncation only; numerical state persists.
                cur['state'] = self._detach_state(cur['state'])
                for key in ['ctx_q','lam_q','jv_q','cont_q','jump_state_q','ema_q','innov_q']:
                    cur[key] = self._detach_deque(cur[key], history + 1)

        if len(set(updates_by_condition.values())) != 1:
            raise RuntimeError(f'condition balancing failed: {updates_by_condition}')
        out = {k: sums[k] / max(seen,1) for k in sums}
        out['optimizer_updates'] = float(sum(updates_by_condition.values()))
        out['updates_per_condition'] = float(next(iter(updates_by_condition.values())))
        return out

    @torch.no_grad()
    def _warm_slow_state(self, prefix_u, dtype=torch.float32):
        state = self.model.init_slow_state(1, self.device, dtype)
        if prefix_u is None or len(prefix_u) == 0:
            return state
        u = torch.as_tensor(prefix_u, dtype=dtype, device=self.device)
        state = self._prime_context_ema(state, u[0:1])
        for t in range(len(u)):
            state, _, _ = self.model.slow_step(state, u[t:t+1])
        return self._detach_state(state)

    @torch.no_grad()
    def _scan_slow_contexts(self, series: ConditionSeries, prefix_u=None):
        self.model.eval()
        state = self._warm_slow_state(prefix_u)
        u = torch.as_tensor(series.u, dtype=torch.float32, device=self.device)
        if (prefix_u is None or len(prefix_u) == 0) and len(u) > 0:
            state = self._prime_context_ema(state, u[0:1])
        ctxs=[]; lams=[]; jvs=[]; conts=[]; jumps=[]; emas=[]; innovations=[]
        for t in range(len(u)):
            pre_ema = state[3]
            innovation = u[t:t+1] - pre_ema
            state, lam, jv = self.model.slow_step(state, u[t:t+1])
            aux = self.model.slow_state_aux(state, lam, jv, innovation=innovation)
            ctxs.append(self.model.slow_context(state).squeeze(0))
            lams.append(lam.squeeze(0)); jvs.append(jv.squeeze(0))
            conts.append(aux['slow_cont_var'].squeeze(0))
            jumps.append(aux['slow_jump_var'].squeeze(0))
            emas.append(aux['slow_input_ema'].squeeze(0))
            innovations.append(aux['jump_innovation'].squeeze(0))
        return tuple(torch.stack(x,0) for x in (ctxs,lams,jvs,conts,jumps,emas,innovations))

    @torch.no_grad()
    def eval_slow_condition(self, series, history, prefix_u=None, batch_size=256, max_points=0, return_detail=False, scaler=None):
        if len(series.u) <= history:
            raise ValueError(f'{series.name} has only {len(series.u)} points; history={history}.')
        n = len(series.u)
        if max_points > 0:
            n = min(n, history + int(max_points))
            series = ConditionSeries(series.name, series.u[:n], series.y[:n])
        ctx_all, lam_all, jv_all, cont_all, jump_state_all, ema_all, innov_all = self._scan_slow_contexts(series, prefix_u=prefix_u)
        u = torch.as_tensor(series.u, dtype=torch.float32, device=self.device)
        y = torch.as_tensor(series.y, dtype=torch.float32, device=self.device)
        targets = list(range(history, len(series.u)))
        preds=[]
        detail = {k: [] for k in [
            'jump_lambda','jump_var','slow_mean','slow_var','fast_var','control_var','control_norm',
            'value_grad_norm','L_mean','slow_context_norm','slow_correction_norm','base_transition_norm',
            'slow_to_base_ratio','slow_var_correction_norm','slowvar_to_base_var_ratio',
            'jump_var_correction_norm','jump_to_base_var_ratio','moment_output_correction',
            'jump_innovation_norm','slow_input_ema_norm','slow_gamma_deviation_norm','slow_beta_norm',
            'slow_gate','slow_drift_score','moment_curvature_norm'
        ]}

        def last_per_sample(diag, key, default=np.nan):
            x = diag.get(key)
            if x is None or not torch.is_tensor(x) or x.numel() == 0:
                return np.full((len(batch_t),), default, dtype=np.float32)
            if x.ndim >= 2:
                x = x[:, -1]
            if x.ndim > 1:
                x = x.float().mean(dim=tuple(range(1, x.ndim)))
            return x.detach().float().cpu().numpy().reshape(-1)

        for st in range(0, len(targets), batch_size):
            batch_t = targets[st:st+batch_size]
            pu = torch.stack([u[t-history:t] for t in batch_t],0)
            py = torch.stack([y[t-history:t] for t in batch_t],0)
            fu = torch.stack([u[t:t+1] for t in batch_t],0)
            sc = torch.stack([ctx_all[t-history:t+1] for t in batch_t],0)
            auxseq = {
                'jump_lambda_seq': torch.stack([lam_all[t-history:t+1] for t in batch_t],0),
                'jump_var_seq': torch.stack([jv_all[t-history:t+1] for t in batch_t],0),
                'slow_cont_var_seq': torch.stack([cont_all[t-history:t+1] for t in batch_t],0),
                'slow_jump_var_seq': torch.stack([jump_state_all[t-history:t+1] for t in batch_t],0),
                'slow_input_ema_seq': torch.stack([ema_all[t-history:t+1] for t in batch_t],0),
                'jump_innovation_seq': torch.stack([innov_all[t-history:t+1] for t in batch_t],0),
            }
            pred, diag = self.model(pu, py, fu, slow_context_seq=sc, slow_aux_seq=auxseq)
            self._finite_tensor('persistent_slow_prediction', pred, f'condition={series.name}')
            preds.append(pred[:,0,0].detach().cpu().numpy())
            if return_detail:
                idx = torch.as_tensor(batch_t, device=self.device)
                total_cv = cont_all.index_select(0,idx) + jump_state_all.index_select(0,idx)
                detail['jump_lambda'].extend(lam_all.index_select(0,idx).mean(-1).cpu().numpy().tolist())
                detail['jump_var'].extend(jv_all.index_select(0,idx).mean(-1).cpu().numpy().tolist())
                if getattr(self.model.flags, 'use_slow', False):
                    c_last = ctx_all.index_select(0,idx)[:,:self.model.c_dim]
                    detail['slow_mean'].extend(c_last.mean(-1).cpu().numpy().tolist())
                else:
                    detail['slow_mean'].extend(np.zeros(len(batch_t), dtype=np.float32).tolist())
                detail['slow_var'].extend(total_cv.mean(-1).cpu().numpy().tolist())
                for outkey, diagkey in [
                    ('fast_var','fast_var_seq'),('control_var','control_std_for_loss'),('control_norm','control_norm_seq'),
                    ('value_grad_norm','value_grad_norm_seq'),('L_mean','L_mean_seq'),
                    ('slow_context_norm','slow_context_norm_seq'),('slow_correction_norm','slow_correction_norm_seq'),
                    ('base_transition_norm','base_transition_norm_seq'),('slow_to_base_ratio','slow_to_base_ratio_seq'),
                    ('slow_var_correction_norm','slow_var_correction_norm_seq'),('slowvar_to_base_var_ratio','slowvar_to_base_var_ratio_seq'),
                    ('jump_var_correction_norm','jump_var_correction_norm_seq'),('jump_to_base_var_ratio','jump_to_base_var_ratio_seq'),
                    ('moment_output_correction','moment_output_correction_seq'),('jump_innovation_norm','jump_innovation_norm_seq'),
                    ('slow_input_ema_norm','slow_input_ema_norm_seq'),('slow_gamma_deviation_norm','slow_gamma_deviation_norm_seq'),
                    ('slow_beta_norm','slow_beta_norm_seq'),('slow_gate','slow_gate_seq'),
                    ('slow_drift_score','slow_drift_score_seq'),('moment_curvature_norm','moment_curvature_norm_seq')]:
                    detail[outkey].extend(last_per_sample(diag,diagkey).tolist())

        pred_scaled=np.concatenate(preds).reshape(-1,1)
        true_scaled=np.asarray(series.y[history:],dtype=np.float32)
        if return_detail:
            if scaler is None: raise ValueError('scaler is required when return_detail=True')
            pred_real=scaler.iy(pred_scaled); true_real=scaler.iy(true_scaled)
            metrics=regression_metrics(true_real,pred_real); metrics.update(horizon_metrics(true_real,pred_real))
            out={
                'condition':np.asarray([series.name]*len(pred_real),dtype=object),'t':np.asarray(targets),
                'pred':pred_real[:,0],'true':true_real[:,0],'residual':true_real[:,0]-pred_real[:,0],
                'jump_count':np.zeros(len(pred_real),dtype=np.float32),
            }
            for k,v in detail.items(): out[k]=np.asarray(v,dtype=np.float32)
            return metrics,out
        return float(np.mean((pred_scaled-true_scaled)**2))

    def eval_condition_macro_persistent_slow(self, train_conditions, valid_conditions, history, batch_size=256):
        by_condition={}
        for name in sorted(valid_conditions):
            by_condition[name]=self.eval_slow_condition(
                valid_conditions[name],history,prefix_u=train_conditions[name].u,batch_size=batch_size,return_detail=False
            )
        return float(np.mean(list(by_condition.values()))),by_condition

    def fit(
        self,
        train_loader,
        valid_loaders,
        epochs=40,
        patience=8,
        *,
        train_conditions=None,
        valid_conditions=None,
        history=8,
        slow_tbptt=128,
        max_train_targets_per_condition=0,
    ):
        best = math.inf
        best_state = None
        bad = 0
        history_rows = []
        use_slow = self._uses_slow()
        if use_slow and (train_conditions is None or valid_conditions is None):
            raise ValueError('chronological TTS training requires train_conditions and valid_conditions')

        for ep in range(1, epochs + 1):
            if use_slow:
                tr = self.train_epoch_persistent_slow(
                    train_conditions, history,
                    slow_tbptt=slow_tbptt,
                    max_targets_per_condition=max_train_targets_per_condition,
                    epoch=ep,
                )
                va, va_by = self.eval_condition_macro_persistent_slow(
                    train_conditions, valid_conditions, history,
                )
            else:
                tr = self.train_epoch(train_loader)
                va, va_by = self.eval_condition_macro(valid_loaders) if valid_loaders else (tr.get('pred', math.inf), {})

            row = {'epoch': ep, **tr, 'valid_macro_mse': va}
            for c, v in va_by.items():
                row[f'valid_mse_{c}'] = v
            history_rows.append(row)
            if va < best - 1e-8:
                best, best_state, bad = va, self.snapshot_model_state(), 0
            else:
                bad += 1
            mode = 'chronological-tts' if use_slow else 'legacy-window'
            print(f'[epoch {ep:03d}] mode={mode} train={tr.get("loss", float("nan")):.6f} '
                  f'pred={tr.get("pred", float("nan")):.6f} val_macro={va:.6f}')
            if bad >= patience:
                break
        if best_state is not None:
            self.restore_model_state(best_state, reset_optimizer=True)
        return history_rows


def _window_condition(trainer, series: ConditionSeries, history, scaler):
    """Exact frozen rolling-window evaluation for models without a slow latent."""
    model = trainer.model
    device = trainer.device
    u, y = series.u, series.y
    if len(u) <= history:
        raise ValueError(f'{series.name} has only {len(u)} points; history={history}.')

    preds, trues, times = [], [], []
    jump_lambda, jump_var, slow_mean, slow_var = [], [], [], []
    control_var, control_norm, value_grad_norm, L_mean = [], [], [], []
    slow_context_norm, slow_correction_norm, base_transition_norm, slow_to_base_ratio = [], [], [], []
    slow_var_correction_norm, slowvar_to_base_var_ratio = [], []
    jump_var_correction_norm, jump_to_base_var_ratio = [], []
    moment_output_correction, jump_innovation_norm, slow_input_ema_norm = [], [], []
    slow_gamma_deviation_norm, slow_beta_norm = [], []
    slow_gate, slow_drift_score, moment_curvature_norm = [], [], []
    fast_var = []

    def _last_scalar(diag, key, default=np.nan):
        x = diag.get(key)
        if x is None:
            return float(default)
        if torch.is_tensor(x):
            if x.numel() == 0:
                return float(default)
            if x.ndim >= 2:
                x = x[:, -1]
            return float(x.detach().float().mean().cpu())
        return float(default)

    for t in range(history, len(u)):
        pu = torch.as_tensor(u[t-history:t][None], dtype=torch.float32, device=device)
        py = torch.as_tensor(y[t-history:t][None], dtype=torch.float32, device=device)
        fu = torch.as_tensor(u[t:t+1][None], dtype=torch.float32, device=device)
        model.eval()
        with torch.no_grad():
            pred, diag = model(pu, py, fu)
        trainer._finite_tensor('test_prediction', pred, f'condition={series.name} t={t}')
        p = float(pred[0, 0, 0].detach().cpu())
        preds.append([p])
        trues.append([float(y[t, 0])])
        times.append(t)
        jump_lambda.append(_last_scalar(diag, 'jump_lambda_seq'))
        jump_var.append(_last_scalar(diag, 'jump_var_seq'))
        slow_mean.append(_last_scalar(diag, 'slow_mean_seq'))
        slow_var.append(_last_scalar(diag, 'slow_var_seq'))
        control_var.append(_last_scalar(diag, 'control_std_for_loss'))
        control_norm.append(_last_scalar(diag, 'control_norm_seq'))
        value_grad_norm.append(_last_scalar(diag, 'value_grad_norm_seq'))
        L_mean.append(_last_scalar(diag, 'L_mean_seq'))
        slow_context_norm.append(_last_scalar(diag, 'slow_context_norm_seq'))
        slow_correction_norm.append(_last_scalar(diag, 'slow_correction_norm_seq'))
        base_transition_norm.append(_last_scalar(diag, 'base_transition_norm_seq'))
        slow_to_base_ratio.append(_last_scalar(diag, 'slow_to_base_ratio_seq'))
        slow_var_correction_norm.append(_last_scalar(diag, 'slow_var_correction_norm_seq'))
        slowvar_to_base_var_ratio.append(_last_scalar(diag, 'slowvar_to_base_var_ratio_seq'))
        jump_var_correction_norm.append(_last_scalar(diag, 'jump_var_correction_norm_seq'))
        jump_to_base_var_ratio.append(_last_scalar(diag, 'jump_to_base_var_ratio_seq'))
        fast_var.append(_last_scalar(diag, 'fast_var_seq'))
        moment_output_correction.append(_last_scalar(diag, 'moment_output_correction_seq'))
        jump_innovation_norm.append(_last_scalar(diag, 'jump_innovation_norm_seq'))
        slow_input_ema_norm.append(_last_scalar(diag, 'slow_input_ema_norm_seq'))
        slow_gamma_deviation_norm.append(_last_scalar(diag, 'slow_gamma_deviation_norm_seq'))
        slow_beta_norm.append(_last_scalar(diag, 'slow_beta_norm_seq'))
        slow_gate.append(_last_scalar(diag, 'slow_gate_seq'))
        slow_drift_score.append(_last_scalar(diag, 'slow_drift_score_seq'))
        moment_curvature_norm.append(_last_scalar(diag, 'moment_curvature_norm_seq'))

    pred = np.asarray(preds, dtype=np.float32)
    true = np.asarray(trues, dtype=np.float32)
    pred_real = scaler.iy(pred)
    true_real = scaler.iy(true)
    if not np.isfinite(pred_real).all():
        raise FloatingPointError(f'non-finite inverse-scaled predictions in {series.name}')
    metrics = regression_metrics(true_real, pred_real)
    metrics.update(horizon_metrics(true_real, pred_real))
    return metrics, {
        'condition': np.asarray([series.name] * len(pred_real), dtype=object),
        't': np.asarray(times),
        'pred': pred_real[:, 0],
        'true': true_real[:, 0],
        'residual': true_real[:, 0] - pred_real[:, 0],
        'jump_lambda': np.asarray(jump_lambda),
        'jump_var': np.asarray(jump_var),
        'jump_count': np.zeros(len(pred_real), dtype=np.float32),
        'slow_mean': np.asarray(slow_mean),
        'slow_var': np.asarray(slow_var),
        'fast_var': np.asarray(fast_var),
        'control_var': np.asarray(control_var),
        'control_norm': np.asarray(control_norm),
        'value_grad_norm': np.asarray(value_grad_norm),
        'L_mean': np.asarray(L_mean),
        'slow_context_norm': np.asarray(slow_context_norm),
        'slow_correction_norm': np.asarray(slow_correction_norm),
        'base_transition_norm': np.asarray(base_transition_norm),
        'slow_to_base_ratio': np.asarray(slow_to_base_ratio),
        'slow_var_correction_norm': np.asarray(slow_var_correction_norm),
        'slowvar_to_base_var_ratio': np.asarray(slowvar_to_base_var_ratio),
        'jump_var_correction_norm': np.asarray(jump_var_correction_norm),
        'jump_to_base_var_ratio': np.asarray(jump_to_base_var_ratio),
        'moment_output_correction': np.asarray(moment_output_correction),
        'jump_innovation_norm': np.asarray(jump_innovation_norm),
        'slow_input_ema_norm': np.asarray(slow_input_ema_norm),
        'slow_gamma_deviation_norm': np.asarray(slow_gamma_deviation_norm),
        'slow_beta_norm': np.asarray(slow_beta_norm),
        'slow_gate': np.asarray(slow_gate),
        'slow_drift_score': np.asarray(slow_drift_score),
        'moment_curvature_norm': np.asarray(moment_curvature_norm),
    }


def prequential_evaluate_conditions(
    trainer,
    conditions: Dict[str, ConditionSeries],
    history,
    horizon,
    scaler,
    max_test_points=0,
    prefix_conditions: Dict[str, ConditionSeries] | None = None,
):
    """Frozen-parameter H=1 evaluation for every condition.

    For chronological TTS variants, ``prefix_conditions`` contains the chronologically earlier
    train+validation inputs.  These inputs warm the slow state only; no target y
    from the prefix is used during test prediction.  Fast OC-NDPLVM windows and
    scored test points are unchanged (the first ``history`` test points are still
    warm-up only), so metric counts remain directly comparable to legacy.
    """
    if horizon != 1:
        raise ValueError('This package is intentionally fixed to H=1.')

    offline_state = trainer.snapshot_model_state()
    per_condition, detail_parts = [], []
    use_slow = trainer._uses_slow()
    if use_slow and prefix_conditions is None:
        raise ValueError('chronological TTS evaluation requires prefix_conditions')

    for name in sorted(conditions):
        trainer.restore_model_state(offline_state, reset_optimizer=True)
        s = conditions[name]
        if use_slow:
            prefix_u = prefix_conditions[name].u
            m, d = trainer.eval_slow_condition(
                s, history, prefix_u=prefix_u, batch_size=256,
                max_points=max_test_points, return_detail=True, scaler=scaler,
            )
        else:
            if max_test_points > 0:
                n = min(len(s.u), max_test_points)
                s = ConditionSeries(name, s.u[:n], s.y[:n])
            m, d = _window_condition(trainer, s, history, scaler)
        per_condition.append({'condition': name, 'n_test': len(d['pred']), **m})
        detail_parts.append(d)

    trainer.restore_model_state(offline_state, reset_optimizer=True)
    keys = ['rmse', 'mae', 'mape', 'r2', 'sep', 'bias', 'bias_se']
    macro = {f'macro_{k}': float(np.mean([r[k] for r in per_condition])) for k in keys}
    # Because the formal protocol uses one fixed random seed, these are
    # condition-level standard errors (SEM across C1..CK), NOT seed-level SE.
    macro_se = {
        f'macro_{k}_se': standard_error([r[k] for r in per_condition])
        for k in ['rmse', 'mae', 'mape', 'r2', 'sep', 'bias']
    }
    all_true = np.concatenate([d['true'] for d in detail_parts])
    all_pred = np.concatenate([d['pred'] for d in detail_parts])
    pooled = {f'pooled_{k}': v for k, v in regression_metrics(all_true, all_pred).items()}
    summary = {
        **macro, **macro_se, **pooled,
        'rmse': macro['macro_rmse'], 'mae': macro['macro_mae'],
        'mape': macro['macro_mape'], 'r2': macro['macro_r2'],
        'sep': macro['macro_sep'], 'bias': macro['macro_bias'],
        'n_conditions': len(per_condition),
        'n_test_total': int(sum(r['n_test'] for r in per_condition)),
        'se_definition': f'condition-level SEM across known conditions; fixed seed={trainer.seed}',
    }
    detail = {}
    for k in [
        'condition', 't', 'pred', 'true', 'residual', 'jump_lambda', 'jump_var',
        'jump_count', 'slow_mean', 'slow_var', 'fast_var', 'control_var',
        'control_norm', 'value_grad_norm', 'L_mean', 'slow_context_norm',
        'slow_correction_norm', 'base_transition_norm', 'slow_to_base_ratio',
        'slow_var_correction_norm', 'slowvar_to_base_var_ratio',
        'jump_var_correction_norm', 'jump_to_base_var_ratio',
        'moment_output_correction', 'jump_innovation_norm', 'slow_input_ema_norm',
        'slow_gamma_deviation_norm', 'slow_beta_norm', 'slow_gate', 'slow_drift_score',
        'moment_curvature_norm',
    ]:
        detail[k] = np.concatenate([d[k] for d in detail_parts])
    return summary, per_condition, detail

"""Gradient-based comparators and the direct canonical Evie-M adapter."""
import importlib
import time

import numpy as np
import torch
from scipy.optimize import linprog, minimize

from evie_m import EvieM
from pde_campaign.optimizers.vendor.soap import SOAP


def relative_balance(loss, previous, initial, weights, lookback, alpha=.999, temperature=1.):
    """Bischof and Kraus relative-loss recurrence, with authors' temperature convention."""
    recent = (loss / (temperature * previous + 1e-12)).softmax(0) * len(loss)
    reference = (loss / (temperature * initial + 1e-12)).softmax(0) * len(loss)
    return alpha * (weights if lookback else reference) + (1 - alpha) * recent


def epo(losses, gram, preference):
    """EPO-Search restricted LP, Mahapatra and Rajan, ICML 2020."""
    weighted = losses * preference
    n = len(weighted)
    if weighted.sum() == 0:
        return preference.copy(), "zero-loss"
    distribution = weighted / weighted.sum()
    logs = np.log(np.maximum(distribution * n, np.finfo(float).tiny))
    imbalance = distribution @ logs
    ca = gram @ (preference * (logs - imbalance))
    matrix = gram
    rhs = np.zeros(n)
    if imbalance > 1e-4:
        mode = "balance"
        objective = ca
        if (ca > 0).any():
            keep = (ca <= 0) | (weighted == weighted.max())
            matrix = matrix[keep]
            rhs = np.where(weighted == weighted.max(), 0, ca)[keep]
    else:
        mode = "dominance"
        objective = gram.sum(axis=0)
        matrix = np.vstack([matrix, ca])
        rhs = np.r_[rhs, min(0, ca.max())]
    scale = np.max(np.abs(matrix), axis=1, initial=0)
    scale[scale == 0] = 1
    objective_scale = max(np.max(np.abs(objective)), np.finfo(float).tiny)
    result = linprog(-objective / objective_scale, A_ub=-matrix / scale[:, None],
                     b_ub=-rhs / scale, A_eq=np.ones((1, n)), b_eq=[1], method="highs")
    if not result.success:
        raise RuntimeError(f"EPO {mode} LP: {result.message}")
    return result.x, mode


class Method:
    def __init__(self, model, job):
        self.params = list(model.parameters())
        self.name = job["method"]
        self.lr = job["lr"]
        self.pi = self.params[0].new_tensor(job["preference"])
        self.diagnostic = self.name in {"randomized-gate", "no-covariance-gate"}
        if self.name in {"Evie-M", "Adam"} or self.diagnostic:
            self.optimizer = EvieM(self.params, job["preference"], lr=self.lr,
                                   **job.get("gate_sensitivity", {}))
            if self.diagnostic:
                self.diagnostic_rng = torch.Generator(device="cpu").manual_seed(job["seed"] * 98123 + 2671)
        elif self.name == "ReLoBRaLo":
            self.optimizer = torch.optim.Adam(self.params, lr=self.lr)
            self.initial = self.previous = self.weights = None
            self.balance_rng = torch.Generator(device="cpu").manual_seed(job["seed"] * 38449 + 9011)
        elif self.name == "SOAP":
            self.optimizer = SOAP(self.params, lr=self.lr, betas=(.99, .99),
                                  weight_decay=0, precondition_frequency=2)
        elif self.name == "MultiAdam":
            self.optimizer = None
            self.m = self.v = None
            self.t = 0
        else:
            self.optimizer = torch.optim.Adam(self.params, lr=self.lr) if self.name == "CAGrad" else None

    def state_dict(self):
        if self.diagnostic:
            return {"canonical": self.optimizer.state_dict(), "rng": self.diagnostic_rng.get_state()}
        if self.name == "ReLoBRaLo":
            return dict(adam=self.optimizer.state_dict(), initial=self.initial, previous=self.previous,
                        weights=self.weights, rng=self.balance_rng.get_state())
        if self.name == "MultiAdam":
            return {"m": self.m, "v": self.v, "t": self.t}
        return self.optimizer.state_dict() if self.optimizer is not None else None

    def load_state_dict(self, state):
        if self.diagnostic:
            self.optimizer.load_state_dict(state["canonical"])
            self.diagnostic_rng.set_state(state["rng"])
        elif self.name == "ReLoBRaLo":
            self.optimizer.load_state_dict(state["adam"])
            for k in ("initial", "previous", "weights"):
                v = state[k]
                setattr(self, k, v.to(self.pi) if v is not None else None)
            self.balance_rng.set_state(state["rng"])
        elif self.name == "MultiAdam":
            self.m = state["m"].to(self.pi) if state["m"] is not None else None
            self.v = state["v"].to(self.pi) if state["v"] is not None else None
            self.t = state["t"]
        elif self.optimizer is not None:
            self.optimizer.load_state_dict(state)

    @torch.no_grad()
    def step(self, a, b, losses):
        if isinstance(self.optimizer, EvieM):
            # Capture the selected tensor from the unmodified canonical call.
            # This worker trains one job in one Python thread.
            module = importlib.import_module(EvieM.__module__)
            original = module.gate
            observed = {}
            def capture(h, covariance, *args, **kwargs):
                start = time.monotonic()
                selected = covariance
                if self.name == "randomized-gate":
                    order = torch.randperm(covariance.numel(), generator=self.diagnostic_rng, device="cpu")
                    selected = covariance[order.to(covariance.device)]
                elif self.name == "no-covariance-gate":
                    selected = covariance.mean().expand_as(covariance)
                tensor, detail = original(h, selected, *args, **kwargs)
                if self.diagnostic:
                    trace = covariance.sum()
                    detail["original_covariance_score_ratio"] = (
                        float((covariance * tensor.square()).sum() / trace) if trace > 0 else None
                    )
                observed.update(tensor=tensor, seconds=time.monotonic() - start)
                return tensor, detail
            module.gate = capture
            try:
                detail = self.optimizer.step(a, b, enabled=self.name != "Adam")
            finally:
                module.gate = original
            x = observed.get("tensor")
            if x is None:
                detail.update(gate_quantiles=[1.]*5, gate_saturation=0., gate_seconds=0.,
                              gate_state="ungated" if self.name == "Adam" else "warmup")
            else:
                cap = self.optimizer.cfg["cap"]
                state = "selected" if detail["distortion"] > 0 else "identity_or_fallback"
                detail.update(gate_quantiles=torch.quantile(x, x.new_tensor([0., .1, .5, .9, 1.])).tolist(),
                              gate_saturation=float(((x-1).abs() >= cap - 1e-6).float().mean()),
                              gate_state=state, gate_seconds=observed["seconds"])
            return detail
        gradients = (a + b) / 2
        info = {}
        if self.name == "ReLoBRaLo":
            loss = self.pi.new_tensor(losses)
            if self.initial is None:
                self.initial = self.previous = loss
                self.weights = torch.ones_like(loss)
            lookback = bool(torch.rand((), generator=self.balance_rng, device="cpu") < .999)
            self.weights = relative_balance(loss, self.previous, self.initial, self.weights, lookback)
            self.previous = loss
            direction = self.weights @ gradients
            info = {"weights": self.weights.tolist(), "lookback_recent": lookback}
        elif self.name == "SOAP":
            direction = gradients.mean(0)
        elif self.name == "MultiAdam":
            if self.m is None:
                self.m, self.v = torch.zeros_like(gradients), torch.zeros_like(gradients)
            self.t += 1
            self.m.mul_(.99).add_(gradients, alpha=.01)
            self.v.mul_(.99).addcmul_(gradients, gradients, value=.01)
            correction = 1 - .99**self.t
            direction = ((self.m / correction) / ((self.v / correction).sqrt() + 1e-8)).mean(0)
        elif self.name == "EPO":
            gram = (gradients.double() @ gradients.double().T).cpu().numpy()
            weights, move = epo(np.asarray(losses), gram, self.pi.double().cpu().numpy())
            direction = self.pi.new_tensor(weights) @ gradients
            info = {"weights": weights.tolist(), "epo_move": move}
        elif self.name == "ConFIG":
            norms = gradients.norm(dim=1)
            normalized = gradients / norms.clamp_min(torch.finfo(gradients.dtype).tiny)[:, None]
            direction = torch.linalg.pinv(normalized.double()) @ torch.ones(len(norms), dtype=torch.float64, device=norms.device)
            direction = direction.to(gradients)
            direction = direction / direction.norm().clamp_min(torch.finfo(direction.dtype).tiny)
            direction = direction * (gradients @ direction).sum()
        elif self.name == "CAGrad":
            gram = (gradients.double() @ gradients.double().T).cpu().numpy()
            # Official two-task/multi-task objective with the rescale=1 convention.
            target = np.ones(len(gram)) / len(gram)
            radius = .5 * np.sqrt(max(0, target @ gram @ target) + 1e-8)
            objective = lambda w: w @ gram @ target + radius * np.sqrt(max(0, w @ gram @ w) + 1e-8)
            result = minimize(objective, target, method="SLSQP", bounds=[(0, 1)] * len(gram),
                              constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1}])
            if not result.success:
                raise RuntimeError(f"CAGrad solver: {result.message}")
            weighted = self.pi.new_tensor(result.x) @ gradients
            direction = (gradients.mean(0) + radius * weighted / (weighted.norm() + 1e-8)) / 1.25
            info["weights"] = result.x.tolist()
        else:
            raise ValueError(f"Unimplemented method {self.name}")
        if not torch.isfinite(direction).all():
            raise FloatingPointError("nonfinite baseline direction")
        offset = 0
        for parameter in self.params:
            value = direction[offset:offset + parameter.numel()].view_as(parameter)
            if self.optimizer is None:
                parameter.add_(value, alpha=-self.lr)
            else:
                parameter.grad = value.clone()
            offset += parameter.numel()
        if self.optimizer is not None:
            self.optimizer.step()
            self.optimizer.zero_grad(set_to_none=True)
        return info

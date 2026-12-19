import csv
import math
from pathlib import Path
import random
import resource
import sys
import time

import numpy as np
import torch

from pde_campaign.benchmarks.manufactured import Manufactured, derivative
from pde_campaign.benchmarks.pinnacle import Pinnacle
from pde_campaign.execution.io import append, atomic, digest, encode, rows
from pde_campaign.optimizers.methods import Method
from pde_campaign.optimizers.pde_aware import PDEAware, sample_moments


class Fourier(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("frequencies", math.pi * torch.arange(1, 5, device="cpu"))

    def forward(self, x):
        features = (x[:, :, None] * self.frequencies).flatten(1)
        return torch.cat([x, features.sin(), features.cos()], dim=1)


class Run:
    def __init__(self, job, root, device, pinnacle_root):
        self.job = job
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.device = torch.device(device)
        dtype = getattr(torch, job["dtype"])
        seed = job["seed"]
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        self.streams = [torch.Generator(device="cpu").manual_seed(seed * 1009 + i * 100003) for i in (1, 2)]
        self.fixed_points = None
        self.like = torch.zeros((), dtype=dtype, device=self.device)
        case = job["case"]
        self.problem = Manufactured(case) if "/" in case else Pinnacle(case, pinnacle_root, self.like)
        k = len(job["preference"])
        if hasattr(self.problem, "groups"):
            self.groups = self.problem.groups(k)
        else:
            self.groups = [[0], list(range(1, len(self.problem.names)))] if k == 2 else [[0], [1], [2]]
        features = [Fourier()] if job.get("fourier") else []
        widths = [self.problem.dimension * (9 if features else 1)] + [job["width"]] * job["depth"] + [self.problem.outputs]
        layers = []
        for j, (a, b) in enumerate(zip(widths, widths[1:])):
            layer = torch.nn.Linear(a, b, dtype=dtype, device="cpu")
            torch.nn.init.xavier_normal_(layer.weight)
            torch.nn.init.zeros_(layer.bias)
            layers.append(layer)
            if j < len(widths) - 2:
                layers.append(torch.nn.Tanh())
        self.model = torch.nn.Sequential(*features, *layers).to(device=self.device, dtype=dtype)
        self.params = list(self.model.parameters())
        self.method = PDEAware(self.params, job["lr"]) if job["method"] == "PDE-aware" else Method(self.model, job)
        self.step = self.calls = self.examples = self.residual_examples = self.coordinate_calls = 0
        self.elapsed = 0.
        self.evaluation = []

    def batch(self, rng):
        return self.problem.sample(self.job["batch"] // 2, rng, self.like)

    def objective(self, points):
        residuals = self.problem.residuals(self.model, points)
        raw = [r.square().mean() for r in residuals]
        normalized = [r / s**2 for r, s in zip(raw, self.problem.scales)]
        scale = self.job.get("task_scale", 1)
        normalized[0] = normalized[0] * scale
        return [sum(normalized[i] for i in indices) for indices in self.groups], raw, residuals

    def gradient(self, points, per_example=False):
        # Count coordinate autodiff separately from parameter gradient traversals.
        original = torch.autograd.grad
        coordinate_calls = 0
        def counted(*args, **kwargs):
            nonlocal coordinate_calls
            coordinate_calls += 1
            return original(*args, **kwargs)
        torch.autograd.grad = counted
        try:
            objective, raw, residuals = self.objective(points)
        finally:
            torch.autograd.grad = original
        examples = self.problem.size(points) if hasattr(self.problem, "size") else sum(len(p) for p in points)
        if per_example:
            if getattr(self.problem, "n_pde", 1) != 1:
                raise ValueError("PDE-aware benchmark requires a single scalar PDE residual")
            mean, second, adjoints, launches = sample_moments(residuals[0], self.params)
            return (mean, second, adjoints, launches, torch.stack(objective).detach(),
                    torch.stack(raw).detach(), examples, len(points[0]), coordinate_calls)
        gradients = []
        for i, loss in enumerate(objective):
            grads = torch.autograd.grad(loss, self.params, retain_graph=i + 1 < len(objective), materialize_grads=True)
            gradients.append(torch.cat([g.detach().flatten() for g in grads]))
        losses = torch.stack(objective).detach()
        if not torch.isfinite(losses).all():
            raise FloatingPointError(f"Nonfinite objective at update {self.step + 1}: {losses.tolist()}")
        return torch.stack(gradients), losses, torch.stack(raw).detach(), examples, len(points[0]), coordinate_calls

    def update(self):
        start = time.monotonic()
        if self.job.get("fixed_collocation"):
            if self.fixed_points is None:
                self.fixed_points = [self.batch(rng) for rng in self.streams]
            batches = self.fixed_points
        else:
            batches = [self.batch(rng) for rng in self.streams]
        aware = isinstance(self.method, PDEAware)
        if aware:
            ma, va, backward_a, launch_a, la, ra, ea, na, coord_a = self.gradient(batches[0], per_example=True)
            mb, vb, backward_b, launch_b, lb, rb, eb, nb, coord_b = self.gradient(batches[1], per_example=True)
        else:
            a, la, ra, ea, na, coord_a = self.gradient(batches[0])
            b, lb, rb, eb, nb, coord_b = self.gradient(batches[1])
            backward_a = launch_a = len(a)
            backward_b = launch_b = len(b)
        gradient_seconds = time.monotonic() - start
        losses = ((la + lb) / 2).tolist()
        if not all(math.isfinite(v) for v in losses):
            raise FloatingPointError(f"Nonfinite training loss at update {self.step + 1}")
        before = torch.cat([p.detach().flatten() for p in self.params])
        opt_start = time.monotonic()
        if aware:
            self.method.step((ma*na + mb*nb)/(na+nb), (va*na + vb*nb)/(na+nb))
            info = {}
        else:
            info = self.method.step(a, b, losses)
        after = torch.cat([p.detach().flatten() for p in self.params])
        if not torch.isfinite(after).all():
            raise FloatingPointError(f"Nonfinite parameters at update {self.step + 1}")
        optimizer_seconds = time.monotonic() - opt_start
        self.step += 1
        self.calls += backward_a + backward_b
        self.examples += ea + eb
        self.residual_examples += na + nb
        self.coordinate_calls += coord_a + coord_b
        norms = cosine = None
        if not aware:
            gradients = (a + b) / 2
            norms = gradients.norm(dim=1)
            cosine = (gradients @ gradients.T) / (norms[:, None] * norms[None, :]).clamp_min(torch.finfo(norms.dtype).tiny)
        state = None if aware else self.method.optimizer
        covariance = getattr(state, "c", None)
        momentum = getattr(state, "m", None)
        variance = getattr(state, "v", None)
        if variance is not None:
            preconditioner = ((variance / (1 - state.cfg["beta2"]**state.t)).sqrt() + state.cfg["eps"]).reciprocal()
        else:
            preconditioner = None
        row = dict(step=self.step, losses=losses, raw_losses=((ra + rb) / 2).tolist(),
                   preference=self.job["preference"], raw_names=self.problem.names,
                   aggregate=sum(w * v for w, v in zip(self.job["preference"], losses)),
                   gradient_norms=norms.tolist() if norms is not None else None,
                   gradient_cosines=cosine.tolist() if cosine is not None else None,
                   parameter_reverse_launches=launch_a+launch_b,
                   update_norm=float((after - before).norm()), lr=self.job["lr"],
                   covariance_trace=float(covariance.sum()) if covariance is not None else None,
                   momentum_norm=float(momentum.norm()) if momentum is not None else None,
                   preconditioner_norm=float(preconditioner.norm()) if preconditioner is not None else None,
                   gradient_seconds=gradient_seconds, optimizer_seconds=optimizer_seconds,
                   gradient_calls=self.calls, coordinate_derivative_calls=self.coordinate_calls,
                   residual_examples=self.residual_examples, examples=self.examples)
        row.update({"gate_quantiles": None, "gate_saturation": None, **info})
        self.elapsed += time.monotonic() - start
        row["train_seconds"] = self.elapsed
        append(self.root / "steps.jsonl", row)

    def evaluate(self, scientific=True):
        start = time.monotonic()
        development = self.job["stage"] == "tune"
        resolution = 33 if development else self.job.get("resolution", 65)
        x, truth, weights = self.problem.reference(resolution, self.like, development)
        with torch.no_grad():
            pred = torch.cat([self.model(chunk) for chunk in x.split(4096)])
        error = (pred - truth).double()
        truth = truth.double()
        quadrature = weights.double()[:, None]
        l2 = (error.square() * quadrature).sum(0).sqrt()
        norm = (truth.square() * quadrature).sum(0).sqrt()
        ratio = [float(a / b) if b > 0 else None for a, b in zip(l2, norm)]
        global_ratio = float(l2.norm() / norm.norm()) if norm.norm() > 0 else None
        rng = torch.Generator(device="cpu").manual_seed(142093 if development else 248193)
        if isinstance(self.problem, Pinnacle):
            self.problem.split = "development" if development else "evaluation"
        points = self.problem.sample(self.job.get("evaluation_batch", 2048), rng, self.like)
        try:
            obj, raw, residuals = self.objective(points)
        finally:
            if isinstance(self.problem, Pinnacle):
                self.problem.split = "train"
        obj = torch.stack(obj).detach().tolist()
        if not all(math.isfinite(v) for v in obj + l2.tolist()):
            raise FloatingPointError("Nonfinite checkpoint evaluation")
        diagnostics = {}
        for name, residual in zip(self.problem.names, residuals):
            v = residual.detach().abs().flatten()
            diagnostics[name] = dict(rms=float(v.square().mean().sqrt()), max=float(v.max()),
                                     abs_quantiles=torch.quantile(v, v.new_tensor([.5, .9, .99])).tolist())
        derivative_error = None
        spectral_bands = None
        temporal = None
        region = None
        if isinstance(self.problem, Manufactured):
            squared = []
            for data in x.split(4096):
                data = data.detach().requires_grad_()
                squared.append(derivative(self.model(data) - self.problem.exact(data), data).detach().square().sum(1))
            derivative_error = float((weights * torch.cat(squared)).sum().sqrt())
            grid_error = error[:, 0].reshape(resolution, resolution)
            if self.problem.kind == "forced_burgers":
                temporal = grid_error.square().mean(1).sqrt().tolist()
                # Sine modes match the homogeneous spatial error only after removing the
                # prediction's endpoint lift. Report the lift separately via BC diagnostics.
                lifted = grid_error - (1-x[:resolution, 1])*grid_error[:, :1] - x[:resolution, 1]*grid_error[:, -1:]
                spectrum = torch.fft.rfft(torch.cat([lifted, -lifted[:, 1:-1].flip(1)], dim=1), dim=1).abs().square().mean(0)
            else:
                region = [float(quadrant.square().mean().sqrt()) for horizontal in grid_error.tensor_split(2, dim=0)
                          for quadrant in horizontal.tensor_split(2, dim=1)]
                spectrum = None
            if spectrum is not None:
                spectral_bands = [float(band.sum()) for band in spectrum.tensor_split(3)]
        row = dict(step=self.step, objectives=obj,
                   raw_losses=dict(zip(self.problem.names, torch.stack(raw).detach().tolist())),
                   relative_l2=global_ratio, relative_l2_by_variable=ratio,
                   absolute_l2=l2.tolist(), rmse=float(l2.square().mean().sqrt()),
                   mae=float((error.abs() * quadrature).sum(0).mean()), linf=float(error.abs().max()),
                   derivative_l2=derivative_error, residual_diagnostics=diagnostics,
                   lifted_spatial_spectral_bands=spectral_bands, time_slice_rmse=temporal,
                   subregion_rmse=region,
                   grid_points=len(x), grid_resolution=resolution, gradient_calls=self.calls,
                   residual_examples=self.residual_examples, examples=self.examples,
                   coordinate_derivative_calls=self.coordinate_calls, train_seconds=self.elapsed, evaluation_seconds=time.monotonic() - start)
        if scientific and not development:
            record = {"coordinates": x.cpu().numpy(), "truth": truth.cpu().numpy(),
                      "prediction": pred.cpu().numpy(), "weights": weights.cpu().numpy()}
            for i, residual in enumerate(residuals):
                record[f"residual_{i}"] = residual.detach().cpu().numpy()
            for i, coordinates in enumerate(points):
                if isinstance(coordinates, tuple):
                    record[f"condition_ids_{i}"] = coordinates[1]
                    coordinates = coordinates[0]
                record[f"residual_coordinates_{i}"] = coordinates.detach().cpu().numpy() if isinstance(coordinates, torch.Tensor) else coordinates
            def write(path):
                with path.open("wb") as stream:
                    np.savez_compressed(stream, **record)
            atomic(self.root / f"predictions-{self.step}.npz", write)
        self.evaluation.append(row)
        return row

    def checkpoint(self, milestone=False):
        state = dict(job=self.job, model={k: v.detach().cpu() for k, v in self.model.state_dict().items()},
                     optimizer=to_cpu(self.method.state_dict()), scheduler=None, fixed_points=to_cpu(self.fixed_points),
                     streams=[rng.get_state() for rng in self.streams],
                     random=random.getstate(), numpy=np.random.get_state(), torch=torch.get_rng_state(),
                     cuda=torch.cuda.get_rng_state(self.device) if self.device.type == "cuda" else None,
                     device_type=self.device.type, step=self.step, calls=self.calls, examples=self.examples,
                     residual_examples=self.residual_examples, coordinate_calls=self.coordinate_calls,
                     elapsed=self.elapsed, evaluation=self.evaluation)
        kind = "milestone" if milestone else "rolling"
        path = self.root / f"{kind}-{self.step:06}.pt"
        atomic(path, lambda temp: torch.save(state, temp))
        atomic(str(path) + ".sha256", lambda temp: temp.write_text(digest(path) + "\n"))
        for old in sorted(self.root.glob("rolling-*.pt"))[:-2]:
            old.unlink()
            Path(str(old) + ".sha256").unlink(missing_ok=True)
        write_csv(self.root / "eval.csv", self.evaluation)
        atomic(self.root / "checkpoint-index.json", lambda temp: temp.write_text(encode([
            {"file": p.name, "sha256": Path(str(p) + ".sha256").read_text().strip()}
            for p in sorted(self.root.glob("*.pt")) if Path(str(p) + ".sha256").exists()
        ])))
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        append(self.root / "resource.jsonl", dict(
            step=self.step, checkpoint_bytes=path.stat().st_size, host_peak_rss_bytes=rss if sys.platform == "darwin" else rss * 1024,
            parameters=sum(p.numel() for p in self.params), optimizer_tensor_bytes=tensor_bytes(state["optimizer"]),
            gpu_peak_allocated=torch.cuda.max_memory_allocated(self.device) if self.device.type == "cuda" else None,
            gpu_peak_reserved=torch.cuda.max_memory_reserved(self.device) if self.device.type == "cuda" else None))

    def restore(self):
        paths = sorted(self.root.glob("*.pt"), key=lambda p: int(p.stem.split("-")[-1]), reverse=True)
        for path in paths:
            sidecar = Path(str(path) + ".sha256")
            if not sidecar.exists() or digest(path) != sidecar.read_text().strip():
                continue
            state = torch.load(path, map_location="cpu", weights_only=False)
            if state["job"] != self.job:
                raise ValueError("Checkpoint does not match the frozen run configuration")
            if state["device_type"] != self.device.type:
                raise ValueError("Resume with the original device type for exact RNG replay")
            self.model.load_state_dict(state["model"])
            self.method.load_state_dict(state["optimizer"])
            for rng, rng_state in zip(self.streams, state["streams"]):
                rng.set_state(rng_state)
            random.setstate(state["random"])
            np.random.set_state(state["numpy"])
            torch.set_rng_state(state["torch"])
            if state["cuda"] is not None:
                torch.cuda.set_rng_state(state["cuda"], self.device)
            self.fixed_points = on_device(state["fixed_points"], self.device)
            for field in ("step", "calls", "examples", "residual_examples", "coordinate_calls", "elapsed", "evaluation"):
                setattr(self, field, state[field])
            self.reconcile_steps()
            write_csv(self.root / "eval.csv", self.evaluation)
            return True
        if paths:
            raise ValueError("No valid checkpoint survived checksum verification")
        self.reconcile_steps()
        return False

    def reconcile_steps(self):
        ledger = self.root / "steps.jsonl"
        if not ledger.exists():
            return
        old = ledger.read_text().splitlines()
        retained = []
        for index, line in enumerate(old, 1):
            if index > self.step:
                break
            import json
            row = json.loads(line)
            if row["step"] != index:
                raise ValueError("Step ledger is not contiguous")
            retained.append(row)
        if len(retained) != self.step:
            raise ValueError("Checkpoint has a missing step ledger prefix")
        if len(old) > len(retained):
            orphan = self.root / f"uncommitted-{time.time_ns()}.jsonl"
            atomic(orphan, lambda temp: temp.write_text("\n".join(old[len(retained):]) + "\n"))
            atomic(ledger, lambda temp: temp.write_text("".join(encode(row) + "\n" for row in retained)))


def on_device(obj, device):
    if isinstance(obj, torch.Tensor):
        return obj.to(device)
    if isinstance(obj, (list, tuple)):
        return type(obj)(on_device(v, device) for v in obj)
    return obj


def to_cpu(obj):
    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu()
    if isinstance(obj, dict):
        return {k: to_cpu(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(to_cpu(v) for v in obj)
    return obj


def tensor_bytes(obj):
    if isinstance(obj, torch.Tensor):
        return obj.numel() * obj.element_size()
    if isinstance(obj, dict):
        return sum(map(tensor_bytes, obj.values()))
    if isinstance(obj, (list, tuple)):
        return sum(map(tensor_bytes, obj))
    return 0


def write_csv(path, records):
    def write(temp):
        columns = list(dict.fromkeys(key for row in records for key in row))
        with temp.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=columns)
            writer.writeheader()
            for row in records:
                writer.writerow({key: encode(value) if isinstance(value, (tuple, list, dict)) else value
                                 for key, value in row.items()})
    atomic(path, write)

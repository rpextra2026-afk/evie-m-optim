"""Pinned PINNacle equations, geometries, conditions and reference preprocessing."""
import importlib
import os
from pathlib import Path
import sys

import numpy as np
import torch


COMMIT = "6f8d69c9c84c41d19644e4ceebdc64c4a11d3adf"
MODULES = {
    "poisson": ("Poisson2D_Classic", "Poisson2D_ManyArea", "PoissonBoltzmann2D", "Poisson3D_ComplexGeometry", "PoissonND"),
    "heat": ("Heat2D_Multiscale", "Heat2D_VaryingCoef", "Heat2D_ComplexGeometry", "Heat2D_LongTime", "HeatND"),
    "burgers": ("Burgers1D", "Burgers2D"),
    "wave": ("Wave1D", "Wave2D_Heterogeneous", "Wave2D_LongTime"),
    "ns": ("NS2D_LidDriven", "NS2D_BackStep", "NS2D_LongTime"),
    "chaotic": ("GrayScottEquation", "KuramotoSivashinskyEquation"),
    "inverse": ("PoissonInv", "HeatInv"),
}
CASES = {case: module for module, cases in MODULES.items() for case in cases}
CORE = ("Poisson2D_Classic", "Poisson2D_ManyArea", "Heat2D_Multiscale", "Burgers1D", "Wave1D")


class Pinnacle:
    def __init__(self, case, root, like):
        root = Path(root).resolve()
        if not (root / "deepxde" / "__init__.py").is_file():
            raise FileNotFoundError(f"Pinned PINNacle source missing at {root}")
        sys.path.insert(0, str(root)) if str(root) not in sys.path else None
        os.environ["DDE_BACKEND"] = "pytorch"
        import deepxde as dde
        if not Path(dde.__file__).is_relative_to(root):
            raise RuntimeError("DeepXDE did not load from the pinned PINNacle tree")
        self.dde = dde
        self.case = case
        self.like = like
        self.device = like.device
        previous = Path.cwd()
        numpy_state = np.random.get_state()
        try:
            os.chdir(root)
            np.random.seed(7931)
            # Avoid an unbounded upstream memoization cache on independently resampled points.
            cache = importlib.import_module("src.utils.func_cache")
            cache.cache_tensor = lambda fn: fn
            module = importlib.import_module("src.pde." + CASES[case])
            with torch.device(self.device):
                self.problem = getattr(module, case)()
        finally:
            os.chdir(previous)
            np.random.set_state(numpy_state)
        self.problem.check()
        self.dimension = self.problem.input_dim
        self.outputs = self.problem.output_dim
        self.geom = getattr(self.problem, "geomtime", None) or self.problem.geom
        self.names = tuple(item["name"] for item in self.problem.loss_config)
        self.n_pde = self.problem.num_pde
        self.conditions = list(self.problem.bcs or [])
        self.initial = [i for i, bc in enumerate(self.conditions) if isinstance(bc, dde.icbc.IC)]
        if case == "Wave1D":
            self.initial = [0, 1]
        # Upstream numerical coefficients are already in benchmark units.
        self.scales = [1.] * len(self.names)
        self.groups_k3 = [list(range(self.n_pde)),
                          [self.n_pde + i for i in self.initial],
                          [self.n_pde + i for i in range(len(self.conditions)) if i not in self.initial]]
        if case == "NS2D_LidDriven":
            self.groups_k3 = [[0], [1, 2], list(range(3, len(self.names)))]
        if case in {"PoissonInv", "HeatInv"}:
            self.groups_k3 = [list(range(self.n_pde)),
                              [self.n_pde + i for i, bc in enumerate(self.conditions) if isinstance(bc, dde.icbc.PointSetBC)],
                              [self.n_pde + i for i, bc in enumerate(self.conditions) if not isinstance(bc, dde.icbc.PointSetBC)]]

    def groups(self, k):
        groups = [list(range(self.n_pde)), list(range(self.n_pde, len(self.names)))] if k == 2 else self.groups_k3
        if len(groups) != k or any(not group for group in groups):
            raise ValueError(f"Undefined K={k} grouping for {self.case}")
        return groups

    def sample(self, size, rng, like):
        memory = np.random.get_state()
        np.random.seed(int(torch.randint(2**31, (), generator=rng, device="cpu")))
        try:
            ns = max(4, size // 4)
            counts = [ns // len(self.conditions)] * len(self.conditions)
            for i in range(ns % len(counts)):
                counts[i] += 1
            arrays = [self.geom.random_points(size - ns, random="pseudo")]
            if self.case == "Poisson2D_Classic":
                # Same official rectangular and circular condition supports.
                # Draw uniform arc length within each prescribed BC stratum.
                n_outer, n_inner = counts
                outer = np.random.uniform(-.5, .5, (n_outer, 2))
                edges = np.random.randint(4, size=n_outer)
                outer[np.arange(n_outer), edges // 2] = .5 * (2 * (edges % 2) - 1)
                centers = np.array([[.3, .3], [-.3, .3], [.3, -.3], [-.3, -.3]])
                angles = np.random.uniform(0, 2*np.pi, n_inner)
                inner = centers[np.random.randint(4, size=n_inner)] + .1*np.column_stack([np.cos(angles), np.sin(angles)])
                return arrays + [outer, inner]
            for i, (condition, count) in enumerate(zip(self.conditions, counts)):
                if isinstance(condition, self.dde.icbc.PointSetBC):
                    # Hash-stable holdout over upstream measurement coordinates.
                    split = getattr(self, "split", "train")
                    if not self.case.endswith("Inv"):
                        arrays.append((condition.points, np.arange(len(condition.points))))
                        continue
                    residue = np.arange(len(condition.points)) % 10
                    eligible = np.flatnonzero({"train": residue >= 2, "development": residue == 0, "evaluation": residue == 1}[split])
                    arrays.append((condition.points[ids := np.random.choice(eligible, count)], ids))
                    continue
                periodic = isinstance(condition, self.dde.icbc.PeriodicBC)
                target = max(1, count // 2) if periodic else count
                for factor in (8, 32, 128):
                    n = max(64, factor * target)
                    if i in self.initial and self.case == "Wave1D":
                        points = self.geom.random_points(n)
                        points[:, -1] = self.problem.bbox[-2]
                    elif i in self.initial:
                        points = self.geom.random_initial_points(n, random="pseudo")
                    else:
                        points = self.geom.random_boundary_points(n, random="pseudo")
                    valid = condition.filter(points)
                    if len(valid) >= target:
                        break
                if len(valid) < target:
                    raise RuntimeError(f"Cannot sample {self.case}/{self.names[self.n_pde + i]}")
                selected = valid[:target]
                arrays.append(condition.collocation_points(selected) if periodic else selected)
        finally:
            np.random.set_state(memory)
        return arrays

    def size(self, points):
        return sum(len(p[0]) if isinstance(p, tuple) else len(p) for p in points)

    def residuals(self, model, points):
        def coordinates(array):
            return torch.as_tensor(array, dtype=self.like.dtype, device=self.device).requires_grad_()

        with torch.device(self.device):
            try:
                x = coordinates(points[0])
                residual = self.problem.pde(x, model(x))
                result = list(residual) if isinstance(residual, (tuple, list)) else [residual]
                for bc, batch in zip(self.conditions, points[1:]):
                    if isinstance(batch, tuple):
                        array, ids = batch
                        x = coordinates(array)
                        result.append(model(x)[:, bc.component:bc.component + 1] - bc.values[ids].to(x))
                        continue
                    # The pinned wrappers assume the dataset never changes and cache by id().
                    for attr in ("boundary_normal", "func"):
                        function = getattr(bc, attr, None)
                        original = getattr(function, "__wrapped__", None)
                        if original is not None:
                            setattr(bc, attr, lambda X, beg, end, aux, f=original: f(X[beg:end]))
                    x = coordinates(batch)
                    result.append(bc.error(batch, x, model(x), 0, len(batch)))
                if len(result) != len(self.names):
                    raise ValueError("PINNacle objective count differs from its declared losses")
                return result
            finally:
                self.dde.grad.clear()

    def reference(self, resolution, like, development=False):
        problem = self.problem
        if problem.ref_data is not None:
            data = problem.ref_data
            # Interleaved native reference IDs, excluded from each other's split.
            dev_mask = np.arange(len(data)) % 5 == 0
            data = data[dev_mask if development else ~dev_mask]
            grid, truth = data[:, :self.dimension], data[:, self.dimension:]
            weight = np.full(len(grid), 1 / len(grid))
        elif problem.ref_sol is not None:
            bounds = np.asarray(problem.bbox).reshape(-1, 2)
            if self.dimension <= 3:
                # Use deterministic cell-center quadrature. Dev points are shifted off eval.
                axis = (np.arange(resolution) + (.25 if development else .5)) / resolution
                mesh = np.stack(np.meshgrid(*([axis] * self.dimension), indexing="ij"), axis=-1)
                grid = mesh.reshape(-1, self.dimension) * np.diff(bounds).ravel() + bounds[:, 0]
            else:
                rng = np.random.default_rng(52493 if development else 85193)
                grid = rng.uniform(bounds[:, 0], bounds[:, 1], (resolution**2, self.dimension))
            geometry = self.problem.geom
            grid = grid[geometry.inside(grid[:, :geometry.dim])]
            truth = problem.ref_sol(grid)
            weight = np.full(len(grid), 1 / len(grid))
        else:
            raise RuntimeError(f"No published reference for {self.case}")
        if truth.shape != (len(grid), self.outputs) or not np.isfinite(truth).all():
            raise ValueError(f"Unusable reference for {self.case}: {truth.shape}")
        return tuple(torch.as_tensor(x, dtype=like.dtype, device=like.device) for x in (grid, truth, weight))

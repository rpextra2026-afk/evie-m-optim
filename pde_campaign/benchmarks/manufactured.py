"""Analytical controls. Coordinates are (x,y) for Poisson and (t,x) for Burgers."""
import math

import torch


def derivative(value, coordinates):
    return torch.autograd.grad(value.sum(), coordinates, create_graph=True)[0]


class Manufactured:
    dimension = 2
    outputs = 1

    def __init__(self, case):
        self.kind, value = case.split("/")
        self.value = float(value)
        self.names = ("residual", "initial", "boundary") if self.kind == "forced_burgers" else ("residual", "boundary")
        self.scales = [1.] * len(self.names)
        if self.kind == "manufactured_poisson":
            self.scales[0] = self.wave_number_squared / 2

    @property
    def wave_number_squared(self):
        return math.pi**2 * (self.value**2 + (self.value + 1)**2)

    def exact(self, points):
        a, b = points.split(1, dim=1)
        if self.kind == "forced_burgers":
            return (-a).exp() * (math.pi * b).sin()
        return (math.pi * self.value * a).sin() * (math.pi * (self.value + 1) * b).sin() + a + b

    def sample(self, size, rng, like):
        sizes = [size // len(self.names)] * len(self.names)
        for index in range(size % len(self.names)):
            sizes[index] += 1
        points = [torch.rand((n, 2), generator=rng, dtype=like.dtype).to(like.device) for n in sizes]
        boundary = points[-1]
        rows = torch.arange(len(boundary), device=like.device)
        if self.kind == "forced_burgers":
            points[1][:, 0] = 0
            boundary[:, 1] = (rows % 2).to(boundary)
        else:
            boundary[rows, rows % 4 // 2] = (rows % 2).to(boundary)
        return points

    def residuals(self, model, points):
        interior = points[0].detach().requires_grad_()
        value = model(interior)
        gradient = derivative(value, interior)
        second = derivative(gradient[:, 1], interior)[:, 1:2]
        exact = self.exact(interior)
        if self.kind == "forced_burgers":
            t, x = interior.split(1, dim=1)
            forcing = (-1 + self.value * math.pi**2) * exact + exact * math.pi * (-t).exp() * (math.pi * x).cos()
            residual = gradient[:, :1] + value * gradient[:, 1:] - self.value * second - forcing
        else:
            laplacian = second + derivative(gradient[:, 0], interior)[:, :1]
            residual = -laplacian - self.wave_number_squared * (exact - interior.sum(1, keepdim=True))
        return [residual] + [model(p) - self.exact(p) for p in points[1:]]

    def reference(self, resolution, like, development=False):
        # Shift development points off the independent trapezoidal evaluation grid.
        axis = torch.linspace(0, 1, resolution, dtype=like.dtype, device=like.device)
        weights = torch.ones_like(axis)
        if development:
            axis = (torch.arange(resolution, dtype=like.dtype, device=like.device) + .5) / resolution
        else:
            weights[[0, -1]] = .5
        grid = torch.cartesian_prod(axis, axis)
        quadrature = torch.outer(weights, weights).flatten()
        return grid, self.exact(grid), quadrature / quadrature.sum()

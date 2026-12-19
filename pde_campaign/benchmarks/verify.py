"""Independent polynomial/analytical checks of the five core operator translations."""
import math

import torch

from pde_campaign.benchmarks.pinnacle import CORE


def check_core(adapter):
    if adapter.case not in CORE:
        return
    points = adapter.sample(64, torch.Generator(device="cpu").manual_seed(107), adapter.like)
    case = adapter.case

    def custom(x):
        a, b = x[:, :1], x[:, 1:2]
        if case == "Heat2D_Multiscale":
            return (20*math.pi*a).sin() * (math.pi*b).sin() * (-1.0016*x[:, 2:3]).exp()
        if case == "Wave1D":
            return (math.pi*a).sin() * (2*math.pi*b).cos() + .5*(4*math.pi*a).sin()*(8*math.pi*b).cos()
        return a.square() + 2*b.square() + a*b

    errors = adapter.residuals(custom, points)
    x = adapter.like.new_tensor(points[0])
    a, b = x[:, :1], x[:, 1:2]
    if case in {"Heat2D_Multiscale", "Wave1D"}:
        target = torch.zeros_like(errors[0])
        for error in errors:
            torch.testing.assert_close(error, torch.zeros_like(error), atol=3e-4, rtol=0)
    elif case == "Burgers1D":
        target = 4*b + a + custom(x)*(2*a+b) - 2*(.01/math.pi)
        ic = adapter.like.new_tensor(points[1])
        torch.testing.assert_close(errors[1], custom(ic) + (math.pi*ic[:, :1]).sin(), atol=2e-6, rtol=2e-6)
        bc = adapter.like.new_tensor(points[2])
        torch.testing.assert_close(errors[2], custom(bc))
    elif case == "Poisson2D_Classic":
        target = torch.full_like(errors[0], 6.)
        for index, level in enumerate((1, 0), 1):
            boundary = adapter.like.new_tensor(points[index])
            torch.testing.assert_close(errors[index], custom(boundary) - level)
    else:
        span = (20 + 2e-5) / 5
        shifted = x.double() + 10 + 1e-5
        idx = torch.floor(shifted/span).to(torch.long)
        pos = shifted - span*idx
        coefficients = torch.as_tensor(adapter.problem.f_cof, device=x.device)
        coef = coefficients[idx[:, 0], idx[:, 1]]
        field = torch.as_tensor(adapter.problem.a_cof, device=x.device)[idx[:, 0], idx[:, 1]]
        expected = 6*field + coef[:, 0, 0] + coef[:, 1, 1] * (math.pi*pos[:, 0]/span).sin() * (math.pi*pos[:, 1]/span).sin()
        target = expected[:, None].to(x)
        coordinates = adapter.like.new_tensor(points[1])
        normal = adapter.like.new_tensor(adapter.geom.boundary_normal(points[1]))
        normal_gradient = torch.cat([2*coordinates[:, :1]+coordinates[:, 1:2],
                                     4*coordinates[:, 1:2]+coordinates[:, :1]], dim=1)
        torch.testing.assert_close(errors[1], (normal * normal_gradient).sum(1, keepdim=True) + custom(coordinates))
    torch.testing.assert_close(errors[0], target, atol=3e-4, rtol=2e-6)

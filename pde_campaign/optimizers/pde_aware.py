"""PDE-aware Algorithm 1 from arXiv:2507.08118, equations (7)–(10)."""
import torch


class PDEAware:
    def __init__(self, params, lr):
        self.params = list(params)
        self.lr = lr
        count = sum(p.numel() for p in self.params)
        self.m = self.params[0].new_zeros(count)
        self.v = torch.zeros_like(self.m)

    @torch.no_grad()
    def step(self, mean, second):
        self.m.mul_(.99).add_(mean, alpha=.01)
        self.v.mul_(.99).add_(second, alpha=.01)
        direction = self.m / (self.v.sqrt() + 1e-8)
        if not torch.isfinite(direction).all():
            raise FloatingPointError("PDE-aware nonfinite update")
        offset = 0
        for parameter in self.params:
            end = offset + parameter.numel()
            parameter.add_(direction[offset:end].view_as(parameter), alpha=-self.lr)
            offset = end

    def state_dict(self):
        return {"m": self.m, "v": self.v}

    def load_state_dict(self, state):
        self.m.copy_(state["m"])
        self.v.copy_(state["v"])


def sample_moments(residual, params, chunk=16):
    """Uncentered moments of every sample gradient, with bounded VJP workspace."""
    values = residual.reshape(-1)
    n = len(values)
    feature_count = sum(p.numel() for p in params)
    total = values.new_zeros(feature_count)
    square = torch.zeros_like(total)
    launches = 0
    for start in range(0, n, chunk):
        end = min(start + chunk, n)
        k = end-start
        seeds = values.new_zeros((k, n))
        seeds[:, start:end] = torch.eye(k, device=values.device, dtype=values.dtype)
        gradients = torch.autograd.grad(values, params, grad_outputs=seeds, is_grads_batched=True,
                                        retain_graph=end < n, allow_unused=True)
        flat = torch.cat([g.detach().reshape(k, -1) if g is not None else values.new_zeros((k, p.numel()))
                          for g, p in zip(gradients, params)], dim=1)
        total += flat.sum(dim=0)
        square += flat.square().sum(dim=0)
        launches += 1
    return total/n, square/n, n, launches

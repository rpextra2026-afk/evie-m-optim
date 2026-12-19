import copy

import pytest
import torch

from evie_m_optim import EvieM


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_adam_progress_and_exact_resume(dtype):
    torch.manual_seed(3)
    p = torch.nn.Parameter(torch.randn(31, dtype=dtype))
    q = torch.nn.Parameter(p.detach().clone())
    opt = EvieM([p], [.2, .3, .5])
    adam = torch.optim.Adam([q], lr=.003)
    A = torch.randn(22, 3, 31, dtype=dtype)
    B = torch.randn_like(A)
    for i in range(10):
        opt.step(A[i], B[i], enabled=False)
        q.grad = opt.pi @ ((A[i] + B[i]) / 2)
        adam.step()
    torch.testing.assert_close(p, q, atol=1e-7 if dtype == torch.float32 else 1e-12,
                               rtol=1e-6 if dtype == torch.float32 else 1e-10)
    for i in range(10, 15):
        info = opt.step(A[i], B[i])
        assert info["sample_progress_error"] < (1e-5 if dtype == torch.float32 else 1e-9)
        assert info["ratio"] <= 1.000001
    clone = torch.nn.Parameter(p.detach().clone())
    other = EvieM([clone], [.2, .3, .5])
    other.load_state_dict(copy.deepcopy(opt.state_dict()))
    for i in range(15, 22):
        opt.step(A[i], B[i])
        other.step(A[i], B[i])
    assert torch.equal(p, clone)


def test_rejects_invalid_replica_without_update():
    p = torch.nn.Parameter(torch.ones(8, dtype=torch.float64))
    opt = EvieM([p], [.5, .5])
    before = p.detach().clone()
    with pytest.raises(ValueError, match="shape"):
        opt.step(torch.zeros(3, 8), torch.zeros(3, 8))
    with pytest.raises(FloatingPointError):
        opt.step(torch.full((2, 8), float("nan"), dtype=p.dtype),
                 torch.zeros(2, 8, dtype=p.dtype))
    assert torch.equal(p, before)
    assert opt.t == 0

"""Predictable, objective-progress-preserving covariance gate.
Current gradient constraints and existing Adam update; selection-dependent noise must be audited."""
import torch
@torch.no_grad()
def gate(h,c,pi,lam=.2,cap=.25,b_override=None):
    dtype=h.dtype
    h,c,pi=h.double(),c.double(),pi.double()
    b=pi@h if b_override is None else b_override.double()
    S=b.square().sum()
    N=c.sum()
    if S<1e-25 or N<1e-25:
        return torch.ones_like(b).to(dtype),dict(ratio=1.,error=0.,distortion=0.,gate_fraction=0.)
    # normalized strictly convex QP for delta=x-1:
    # min c/N dot (1+delta)^2 + lam*b²/S dot delta² + ridge*||delta||²
    # subject to H diag(b) delta = 0.
    cn=c/N
    diag=cn+lam*b.square()/S+1e-4/b.numel()
    inv=1/diag
    u=-cn*inv
    L=h*b
    L=L/L.norm(dim=1,keepdim=True).clamp_min(1e-20)
    # whiten constraints; SVD avoids squaring condition number; tiny singular values
    # discarded with explicit residual verification/fallback.
    C=L*inv.sqrt()
    _,s,Vh=torch.linalg.svd(C,full_matrices=False)
    V=Vh[s>s.max()*1e-12]
    z=u/inv.sqrt()
    delta=(z-V.T@(V@z))*inv.sqrt()
    # Uniform shrink towards feasible anchor preserves linear equalities.
    delta=delta*min(1.,cap/max(float(delta.abs().max()),1e-20))
    x=1+delta
    err=float((L@delta).abs().max()/(b.abs().max().clamp_min(1e-20)))
    ratio=float((cn*x.square()).sum())
    distortion=float((b*delta).square().sum()/S)
    if not torch.isfinite(x).all() or err>1e-9 or ratio>1.000001:
        x=torch.ones_like(b);ratio=1.;distortion=0.
    return x.to(dtype),dict(ratio=ratio,error=err,distortion=distortion,gate_fraction=float((abs(x-1)>.1).float().mean()))

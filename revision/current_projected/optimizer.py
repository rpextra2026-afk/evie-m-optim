"""Evie-M projected Adam output, the exact current_projected candidate.
Caller computes independent objective-gradient matrix replicas A,B at same theta.
Rows are unweighted gradients; preference is applied here. All task gradients and
optimizer buffers must be on same device. No assertion of stochastic descent."""
import torch
try:
    from .gate import gate
except ImportError:
    from gate import gate

class ProjectedAdam:
    def __init__(self, params, preference, lr=.003, beta1=.9, beta2=.999,
                 cov_beta=.9, eps=1e-8, lam=.2, cap=.25, warmup=8):
        self.params=list(params)
        if not self.params:raise ValueError('empty parameters')
        dev=self.params[0].device;dtype=self.params[0].dtype
        if any(p.device!=dev or p.dtype!=dtype for p in self.params):raise ValueError('mixed device/dtype unsupported')
        self.pi=torch.as_tensor(preference,device=dev,dtype=dtype)
        if self.pi.ndim!=1 or len(self.pi)<2 or not torch.isfinite(self.pi).all() or not (self.pi>0).all():raise ValueError('positive finite preference required')
        self.pi=self.pi/self.pi.sum()
        self.cfg=dict(lr=lr,beta1=beta1,beta2=beta2,cov_beta=cov_beta,eps=eps,lam=lam,cap=cap,warmup=warmup)
        n=sum(p.numel() for p in self.params)
        self.m=torch.zeros(n,device=dev,dtype=dtype);self.v=torch.zeros_like(self.m);self.c=torch.zeros_like(self.m);self.t=0

    @torch.no_grad()
    def step(self,A,B,enabled=True):
        if A.shape!=(len(self.pi),self.m.numel()) or A.shape!=B.shape:raise ValueError('invalid gradient matrix shape')
        if A.device!=self.m.device or B.device!=self.m.device or A.dtype!=self.m.dtype or B.dtype!=self.m.dtype:raise ValueError('gradient device/dtype mismatch')
        if not torch.isfinite(A).all() or not torch.isfinite(B).all():raise FloatingPointError('nonfinite gradient input')
        c=self.cfg;t=self.t;G=(A+B)/2;g=self.pi@G
        m=self.m*c['beta1']+(1-c['beta1'])*g
        v=self.v*c['beta2']+(1-c['beta2'])*g.square()
        den=(v/(1-c['beta2']**(t+1))).sqrt()+c['eps']
        W=den.rsqrt();mhat=m/(1-c['beta1']**(t+1))
        if enabled and t>=c['warmup'] and t>0:
            x,info=gate(G*W,self.c/(1-c['cov_beta']**t)*W.square(),self.pi,c['lam'],c['cap'],b_override=mhat*W)
        else:
            x=torch.ones_like(m);info=dict(ratio=1.,error=0.,distortion=0.,gate_fraction=0.)
        anchor=mhat/den;d=x*anchor
        if not torch.isfinite(d).all():raise FloatingPointError('nonfinite update')
        info.update(sample_progress_anchor=(G@anchor).tolist(),sample_progress_gated=(G@d).tolist(),sample_progress_error=float((G@(d-anchor)).abs().max()))
        off=0
        for p in self.params:
            n=p.numel();p.add_(d[off:off+n].view_as(p),alpha=-c['lr']);off+=n
        delta=self.pi@(A-B)
        self.c.mul_(c['cov_beta']).add_(delta.square()/4,alpha=1-c['cov_beta'])
        self.m.copy_(m);self.v.copy_(v);self.t=t+1
        return info

    def state_dict(self):
        return dict(cfg=dict(self.cfg),pi=self.pi.detach().cpu().clone(),m=self.m.detach().cpu().clone(),v=self.v.detach().cpu().clone(),c=self.c.detach().cpu().clone(),t=self.t)
    def load_state_dict(self,state):
        if state['cfg']!=self.cfg or not torch.allclose(state['pi'].to(self.pi),self.pi):raise ValueError('optimizer checkpoint config mismatch')
        for k in ('m','v','c'):
            dest=getattr(self,k);src=state[k]
            if dest.shape!=src.shape:raise ValueError('checkpoint shape mismatch')
            dest.copy_(src.to(dest))
        self.t=int(state['t'])

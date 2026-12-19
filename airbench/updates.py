"""Filter-only optimizer alternatives. All other groups use upstream SGD."""
import math

import torch

from . import airbench94_muon as ref
from muon_opt.directions import qr_direction


def unit(x):
    return x / x.norm().clamp_min(1e-12)


def transform(b, method, ns, steps=3, mix=0.25, alpha=0.5):
    """Return a direction and (for diagnostics only) the mixing coefficient."""
    if method == "qr":
        return qr_direction(b.float()), None
    if method == "power":
        u, s, vh = torch.linalg.svd(b.float(), full_matrices=False)
        mask = s > s[0] * max(b.shape) * torch.finfo(s.dtype).eps
        h = (u * (s.pow(alpha) * mask)) @ vh
        return math.sqrt(min(b.shape)) * unit(h), None

    q = ns(b, steps=steps)
    if method == "keller":
        return q, None
    q = q.float()
    if method == "rms":
        return math.sqrt(min(b.shape)) * unit(q), None
    if method not in ("fixed", "adaptive"):
        raise ValueError(method)
    if mix == 0:
        return q, q.new_zeros(())
    z, x = unit(q), unit(b.float())
    weight = q.new_tensor(mix)
    if method == "adaptive":
        weight = weight * (1 - (x * z).sum().clamp(0, 1))
    return unit(torch.lerp(z, x, weight)) * q.norm(), weight


class Variant(ref.Muon):
    """Same momentum, lookahead and weight normalization as airbench94_muon."""
    def __init__(self, params, cfg, ns, diagnostics=False):
        super().__init__(params, lr=cfg["lr"], momentum=0.6, nesterov=True)
        self.cfg = cfg
        self.ns = ns
        self.diagnostics = diagnostics
        self.stats = []

    @torch.no_grad()
    def step(self):
        batch = []
        for group in self.param_groups:
            beta = group["momentum"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                state = self.state[p]
                if not state:
                    state["momentum_buffer"] = torch.zeros_like(p.grad)
                buf = state["momentum_buffer"]
                buf.mul_(beta).add_(p.grad)
                g = p.grad.add(buf, alpha=beta)
                p.mul_(len(p)**0.5 / p.norm())
                b = g.reshape(len(g), -1)
                d, weight = transform(b, ns=self.ns, **self.cfg["direction"])
                p.add_(d.view_as(p), alpha=-group["lr"])
                if self.diagnostics:
                    x = d.float()
                    z = unit(x) * math.sqrt(min(x.shape))
                    gram = z @ z.T if z.shape[0] <= z.shape[1] else z.T @ z
                    residual = (gram - torch.eye(len(gram), device=x.device)).norm() / math.sqrt(len(gram))
                    batch.append(torch.stack((x.square().mean().sqrt(), residual,
                                              (unit(b.float()) * unit(x)).sum(),
                                              x.new_zeros(()) if weight is None else weight)))
        if batch:
            self.stats.append(torch.stack(batch))


class FP32Filters:
    """Conventional baselines with FP32 master filters; no Muon weight rescale."""
    def __init__(self, params, method, lr):
        self.params = params
        self.master = [p.detach().float().clone().requires_grad_() for p in params]
        if method == "sgd":
            self.opt = torch.optim.SGD(self.master, lr=lr, momentum=0.9, nesterov=True)
        elif method == "adamw":
            self.opt = torch.optim.AdamW(self.master, lr=lr, weight_decay=0.01)
        else:
            raise ValueError(method)
        self.param_groups = self.opt.param_groups

    @torch.no_grad()
    def step(self):
        for p, m in zip(self.params, self.master):
            m.grad = None if p.grad is None else p.grad.float()
        self.opt.step()
        for p, m in zip(self.params, self.master):
            p.copy_(m)


def optimizer(filters, cfg, compile_ns, diagnostics):
    d = cfg["direction"]
    if d["method"] in ("sgd", "adamw"):
        return FP32Filters(filters, d["method"], cfg["lr"])
    if compile_ns and not diagnostics and d["method"] == "keller" and d["steps"] == 3:
        return ref.Muon(filters, lr=cfg["lr"], momentum=0.6, nesterov=True)
    ns = ref.zeropower_via_newtonschulz5
    return Variant(filters, cfg, ns if compile_ns else ns.__wrapped__, diagnostics)

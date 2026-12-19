"""Matrix updates before learning rate and decoupled decay."""
import torch
from .newton_schulz import scale_orthogonal_update, zeropower_via_newtonschulz5

METHODS = ("shape", "rms", "qr", "fixed", "adaptive", "momentum", "power")


def unit(x):
    return x / x.square().mean().sqrt().clamp_min(1e-12)


def qr_direction(x):
    a = x if x.size(0) >= x.size(1) else x.T
    q, r = torch.linalg.qr(a, mode="reduced")
    d = r.diagonal()
    # Suppress arbitrary completion columns with numerically zero pivots.
    tol = torch.finfo(a.dtype).eps * max(a.shape) * a.norm(dim=0).amax()
    q = q * (d.sign() * (d.abs() > tol))
    return q if a is x else q.T


def direction(matrix, group):
    method = group.get("method", "shape")
    x = matrix.float()
    mix = x.new_zeros(())
    if method == "qr":
        h = qr_direction(x)
    elif method == "momentum":
        h = x
    elif method == "power":
        u, s, vh = torch.linalg.svd(x, full_matrices=False)
        mask = s > s[0] * max(x.shape) * torch.finfo(x.dtype).eps
        h = (u * (s.pow(group["alpha"]) * mask)) @ vh
    elif method in ("shape", "rms", "fixed", "adaptive"):
        q = zeropower_via_newtonschulz5(matrix, steps=group["ns_steps"]).float()
        if method == "shape":
            return scale_orthogonal_update(q, group["adjust_lr"]), mix
        h = q
        if method in ("fixed", "adaptive"):
            b, z = unit(x), unit(q)
            mix = x.new_tensor(group["mix"])
            if method == "adaptive":
                mix = mix * (1 - (b * z).mean().clamp(0, 1))
            h = torch.lerp(z, b, mix)
    else:
        raise ValueError(method)
    return 0.2 * unit(h), mix

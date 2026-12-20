"""Adapted from Keller Jordan's airbench94_muon.py (see LICENSE)."""
from copy import copy
from time import perf_counter

import torch
import torch.nn.functional as F

from . import airbench94_muon as ref
from .updates import optimizer


def split_indices(labels, seed=2026):
    rng = torch.Generator().manual_seed(seed)
    labels = labels.cpu()
    mask = torch.zeros(len(labels), dtype=torch.bool)
    for c in range(10):
        ids = torch.where(labels == c)[0]
        mask[ids[torch.randperm(len(ids), generator=rng)[:len(ids)//10]]] = True
    return torch.where(~mask)[0], torch.where(mask)[0]


def subset(loader, idx, train=False):
    data = copy(loader)
    data.images = loader.images[idx].contiguous(memory_format=torch.channels_last)
    data.labels = loader.labels[idx]
    data.shuffle = data.drop_last = train
    if not train:
        data.aug = {}
    data.epoch, data.proc_images = 0, {}
    return data


def loaders(root, final):
    train = ref.CifarLoader(root, train=True, batch_size=2000, aug=dict(flip=True, translate=2))
    if final:
        return train, ref.CifarLoader(root, train=False, batch_size=2000)
    tr, val = split_indices(train.labels)
    return subset(train, tr, True), subset(train, val)


def fit(model, train, check, cfg, seed, compiled=True, diagnostics=False, epochs=8):
    torch.manual_seed(seed)
    train.epoch, train.proc_images = 0, {}
    model.reset()
    model.zero_grad(set_to_none=True)
    filters = [p for p in model.parameters() if p.ndim == 4 and p.requires_grad]
    biases = [p for n, p in model.named_parameters() if "norm" in n and p.requires_grad]
    assert len(filters) == 6
    wd = 2e-6 * train.batch_size
    groups = [dict(params=params, lr=lr, weight_decay=wd/lr)
              for params, lr in [([model.whiten.bias], .053), (biases, .053), ([model.head.weight], .67)]]
    gpu = train.images.is_cuda
    aux = torch.optim.SGD(groups, momentum=.85, nesterov=True, fused=gpu)
    opt = optimizer(filters, cfg, compiled, diagnostics)
    all_groups = aux.param_groups + opt.param_groups
    for g in all_groups:
        g["initial_lr"] = g["lr"]
    steps, freeze = epochs * len(train), 3 * len(train)

    def clock():
        if gpu:
            torch.cuda.synchronize()
        return perf_counter()

    start = clock()
    model.init_whiten(train.normalize(train.images[:5000]))
    step = 0
    model.train()
    for _ in range(epochs):
        for x, y in train:
            logits = model(x, whiten_bias_grad=step < freeze)
            loss = F.cross_entropy(logits, y, label_smoothing=.2, reduction="sum")
            loss.backward()
            for i, g in enumerate(all_groups):
                g["lr"] = g["initial_lr"] * max(0., 1 - step / (freeze if i == 0 else steps))
            aux.step()
            opt.step()
            model.zero_grad(set_to_none=True)
            step += 1
    elapsed = clock() - start
    # The summed, label-smoothed loss is computed in FP16 as upstream does, and
    # its value overflows to inf once the model is confident even though every
    # gradient is finite (see scripts/debug_fp16_loss.py). Test what training
    # actually depends on: the last logits and all weights.
    finite = torch.isfinite(logits.detach()).all() and all(
        torch.isfinite(p).all() for p in model.parameters())
    if step != steps or not finite:
        raise FloatingPointError(f"invalid run at step {step}: {cfg}, seed {seed}")
    result = dict(steps=step, train_s=elapsed, seed=seed, config=cfg)
    for level, name in [(0, "plain"), (2, "tta")]:
        start = clock()
        preds = ref.infer(model, check, tta_level=level)
        result[name+"_s"] = clock() - start
        if not torch.isfinite(preds).all():
            raise FloatingPointError(f"nonfinite logits: {cfg}, seed {seed}")
        result[name] = (preds.argmax(1) == check.labels).float().mean().item()
    if diagnostics and getattr(opt, "stats", None):
        stats = torch.stack(opt.stats)
        result["layer_means"] = stats.mean(0).tolist()
        result["step_means"] = stats.mean(1).tolist()
    return result

"""Why engine.fit reported a non-finite loss for the unmodified Keller recipe.

Hypothesis: the summed, label-smoothed cross entropy is evaluated in FP16. Its
value exceeds the FP16 maximum (65504) once the model is confident, because the
smoothing term adds -log p over all 2000 x 10 entries. The value becomes inf
while every gradient stays finite, since backward never uses the summed value.

This script repeats the Keller run in eager mode and records, per step, the
FP16 loss, the same loss recomputed in FP64 from the same logits, and whether
logits, gradients and weights are finite. No result file is written.

  python scripts/debug_fp16_loss.py --data cifar10
"""
import argparse
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from airbench.engine import loaders, ref
from airbench.protocol import cfg
from airbench.updates import optimizer

parser = argparse.ArgumentParser()
parser.add_argument("--data", default="cifar10")
args = parser.parse_args()

train, check = loaders(args.data, False)
model = ref.CifarNet().cuda().to(memory_format=torch.channels_last)
torch.manual_seed(999)
model.reset()
filters = [p for p in model.parameters() if p.ndim == 4 and p.requires_grad]
biases = [p for n, p in model.named_parameters() if "norm" in n and p.requires_grad]
wd = 2e-6 * train.batch_size
groups = [dict(params=params, lr=lr, weight_decay=wd / lr)
          for params, lr in [([model.whiten.bias], .053), (biases, .053), ([model.head.weight], .67)]]
aux = torch.optim.SGD(groups, momentum=.85, nesterov=True, fused=True)
opt = optimizer(filters, cfg("keller"), False, False)
all_groups = aux.param_groups + opt.param_groups
for g in all_groups:
    g["initial_lr"] = g["lr"]
steps, freeze = 8 * len(train), 3 * len(train)
model.init_whiten(train.normalize(train.images[:5000]))
model.train()
step = 0
rows = []
for _ in range(8):
    for x, y in train:
        logits = model(x, whiten_bias_grad=step < freeze)
        loss = F.cross_entropy(logits, y, label_smoothing=.2, reduction="sum")
        loss.backward()
        exact = F.cross_entropy(logits.detach().double(), y, label_smoothing=.2, reduction="sum").item()
        grads_ok = all(torch.isfinite(p.grad).all().item() for p in model.parameters() if p.grad is not None)
        for i, g in enumerate(all_groups):
            g["lr"] = g["initial_lr"] * max(0., 1 - step / (freeze if i == 0 else steps))
        aux.step()
        opt.step()
        model.zero_grad(set_to_none=True)
        weights_ok = all(torch.isfinite(p).all().item() for p in model.parameters())
        rows.append((step, loss.item(), str(loss.dtype), exact, torch.isfinite(logits).all().item(), grads_ok, weights_ok))
        step += 1

print("step  fp16_loss  fp64_loss  logits_finite grads_finite weights_finite")
for r in rows[::16] + rows[-3:]:
    print(f"{r[0]:4d}  {r[1]:9.1f}  {r[3]:9.1f}  {r[4]}  {r[5]}  {r[6]}")
bad = [r for r in rows if not torch.isfinite(torch.tensor(r[1]))]
print("loss dtype:", rows[0][2])
print("steps with non-finite FP16 loss:", len(bad), "of", len(rows), "first at", bad[0][0] if bad else None)
print("largest FP64 loss among finite-FP16 steps:", max((r[3] for r in rows if r not in bad), default=None))
print("smallest FP64 loss among non-finite-FP16 steps:", min((r[3] for r in bad), default=None))
print("all logits finite:", all(r[4] for r in rows), "| all grads finite:", all(r[5] for r in rows),
      "| all weights finite:", all(r[6] for r in rows))
for level, name in [(0, "plain"), (2, "tta")]:
    preds = ref.infer(model, check, tta_level=level)
    print(name, "val acc:", (preds.argmax(1) == check.labels).float().mean().item(), "finite:", torch.isfinite(preds).all().item())

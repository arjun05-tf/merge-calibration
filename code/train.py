"""Stage 1: self-supervised base (rotation prediction), then LP-FT per task/seed/budget."""
import os, sys, time, torch, torch.nn as nn, torch.nn.functional as F
from common import *

os.makedirs(CK, exist_ok=True)
data = load_tasks()


def train(bb, head, x, y, steps, seed, lr=1e-3, bs=128, rot=False):
    g = torch.Generator().manual_seed(seed)
    opt = torch.optim.Adam(list(bb.parameters()) + list(head.parameters()), lr=lr)
    bb.train()
    for s in range(steps):
        i = torch.randint(0, len(x), (bs,), generator=g)
        xb, yb = x[i], y[i]
        if rot:  # rotation pretext: label = number of 90-degree turns
            yb = torch.randint(0, 4, (bs,), generator=g)
            xb = torch.stack([torch.rot90(a, int(k), (1, 2)) for a, k in zip(xb, yb)])
        loss = F.cross_entropy(head(bb(xb)), yb)
        opt.zero_grad(); loss.backward(); opt.step()


if not os.path.exists(CK + 'base.pt'):
    torch.manual_seed(0)
    bb, h = backbone(), nn.Linear(256, 4)
    x = torch.cat([data['MNIST']['xtr'], data['FMNIST']['xtr']])
    t = time.time(); train(bb, h, x, torch.zeros(len(x)), 4000, 0, rot=True)
    print('pretrain s', time.time() - t)
    torch.save(bb.state_dict(), CK + 'base.pt')

BUDGETS = [int(b) for b in sys.argv[1].split(',')] if len(sys.argv) > 1 else [100, 400, 1600]
for seed in [0, 1, 2]:
    for steps in BUDGETS:
        for task in TASKS:
            f = f'{CK}{task}_s{seed}_n{steps}.pt'
            if os.path.exists(f): continue
            torch.manual_seed(seed)
            bb, h = backbone(), nn.Linear(256, 10)
            bb.load_state_dict(torch.load(CK + 'base.pt'))
            d = data[task]; t = time.time()
            # LP-FT (Kumar et al. 2022): linear probe on frozen features, then full fine-tuning
            bb.eval()
            with torch.no_grad():
                fx = torch.cat([bb(d['xtr'][i:i + 5000]) for i in range(0, 50000, 5000)])
            train(nn.Identity(), h, fx, d['ytr'], 1000, seed + 50, lr=1e-2, bs=256)
            train(bb, h, d['xtr'], d['ytr'], steps, seed + 100, lr=3e-4)
            m = metrics(logits(bb, h, d['xva']), d['yva'])
            print(task, seed, steps, f'{time.time()-t:.0f}s', {k: round(v, 4) for k, v in m.items()}, flush=True)
            torch.save(dict(bb=bb.state_dict(), head=h.state_dict()), f)

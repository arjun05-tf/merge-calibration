"""Second trainer for the normalisation variants, run in parallel with rerun.py train.
Walks the work in reverse order so the two processes rarely pick the same checkpoint."""
import os, sys, torch, torch.nn as nn
sys.argv = ['x', 'none']
from rerun import make, train, lpft, data, CKD
from common import TASKS
for arch in os.environ.get('ARCHS', 'ln,bn').split(','):
    os.makedirs(CKD[arch], exist_ok=True)
    if not os.path.exists(CKD[arch] + 'base.pt'):
        torch.manual_seed(0); bb, h = make(arch), nn.Linear(256, 4)
        x = torch.cat([data['MNIST']['xtr'], data['FMNIST']['xtr']])
        train(bb, h, x, torch.zeros(len(x)), 4000, 0, lr=1e-3, rot=True)
        torch.save(bb.state_dict(), CKD[arch] + 'base.pt'); print('pretrained', arch, flush=True)
    base = torch.load(CKD[arch] + 'base.pt')
    for seed in (2, 1, 0):
        for t in reversed(TASKS):
            f = f'{CKD[arch]}{t}_s{seed}_n1600.pt'
            if os.path.exists(f): continue
            bb, h = lpft(arch, base, t, seed, 1600, 3e-4)
            torch.save(dict(bb=bb.state_dict(), head=h.state_dict()), f); print('trained', f, flush=True)

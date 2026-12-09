"""Reliability diagrams: fine-tuned vs Avg vs TA (accuracy-selected lambda from phase2.json), 1600 steps,
standard and small-data sources, all 6 pairs x 2 tasks x 3 seeds pooled (test sets)."""
import json, itertools, torch, torch.nn as nn, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from common import *

data = load_tasks(); base = torch.load(CK + 'base.pt'); th0 = flat(base)
import glob
lam = {(r['setting'], r['seed'], r['combo']): r['lam'] for f in glob.glob('results_v2/follow_*.json') for r in json.load(open(f))['rows']
       if r['kind'] == 'merge' and r['method'] == 'ta' and r['rule'] == 'acc'}  # v2: lambda chosen on val[0:1000]
pool = {}
for setting, suf in [('std', 'n1600'), ('small', 'small')]:
    for seed in (0, 1, 2):
        ck = {t: torch.load(f'{CK}{t}_s{seed}_{suf}.pt') for t in TASKS}
        tau = {t: flat(ck[t]['bb']) - th0 for t in TASKS}
        for a, b in itertools.combinations(TASKS, 2):
            vecs = {'Fine-tuned': None, 'Avg': 0.5 * (tau[a] + tau[b]), 'TA': lam[(setting, seed, f'{a}+{b}')] * (tau[a] + tau[b])}
            for name, v in vecs.items():
                for t in (a, b):
                    bb = backbone(); bb.load_state_dict(unflat(th0 + (tau[t] if v is None else v), base))
                    h = nn.Linear(256, 10); h.load_state_dict(ck[t]['head'])
                    p = logits(bb, h, data[t]['xte']).softmax(1); c, pr = p.max(1)
                    pool.setdefault((setting, name), []).append(torch.stack([c, (pr == data[t]['yte']).float()], 1))
        print(setting, seed, flush=True)

plt.rcParams.update({'font.size': 8, 'font.family': 'serif', 'font.serif': ['TeX Gyre Termes', 'DejaVu Serif'],
                     'mathtext.fontset': 'stix', 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.titlesize': 8, 'legend.fontsize': 6.5})
fig, ax = plt.subplots(2, 3, figsize=(7, 4.4), sharex=True, sharey=True)
edges = np.linspace(0, 1, 16); out = {}
for i, (setting, lab) in enumerate([('std', 'standard sources'), ('small', 'small-data sources')]):
    for j, name in enumerate(['Fine-tuned', 'Avg', 'TA']):
        x = torch.cat(pool[(setting, name)]).numpy(); c, y = x[:, 0], x[:, 1]
        idx = np.clip(np.digitize(c, edges[1:-1]), 0, 14)
        acc = np.array([y[idx == b].mean() if (idx == b).any() else np.nan for b in range(15)])
        w = np.array([(idx == b).mean() for b in range(15)])
        conf = np.array([c[idx == b].mean() if (idx == b).any() else np.nan for b in range(15)])
        ece = np.nansum(w * np.abs(acc - conf)); gap = c.mean() - y.mean()
        out[f'{setting}_{name}'] = dict(ece=float(ece), gap=float(gap), acc=float(y.mean()), n=int(len(c)))
        a = ax[i, j]
        a.bar(edges[:-1], acc, width=1 / 15, align='edge', color='#4292c6', edgecolor='white', lw=.4, label='accuracy')
        a.bar(edges[:-1], conf - acc, bottom=acc, width=1 / 15, align='edge', color='#ef3b2c', alpha=.35, lw=0, label='gap')
        a.plot([0, 1], [0, 1], 'k--', lw=.7)
        a.text(.04, .88, f'ECE {ece:.3f}\nconf$-$acc {gap:+.3f}', transform=a.transAxes, fontsize=7, va='top')
        a.set_title(f'{name}, {lab}', fontsize=8)
        if i == 1: a.set_xlabel('confidence')
        if j == 0: a.set_ylabel('accuracy')
ax[0, 0].legend(frameon=False, fontsize=6, loc='upper left', bbox_to_anchor=(0.0, 0.74))
plt.tight_layout(); plt.savefig('../paper/fig_reliability.pdf')
json.dump(out, open('reliability.json', 'w'), indent=1); print(json.dumps(out, indent=1))

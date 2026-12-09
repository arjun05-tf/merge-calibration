"""Phase 2: (E1) overconfident sources via small-data fine-tuning, (E2) finer lambda grid near zero,
(E3) lambda selected by validation NLL instead of accuracy. Reuses the 1600-step checkpoints as 'std'."""
import os, json, itertools, time, torch, torch.nn as nn, numpy as np
from common import *
from train import train  # train.py skips work whose checkpoints already exist

data = load_tasks()
base = torch.load(CK + 'base.pt'); th0 = flat(base)

# E1: overconfident sources: same LP-FT recipe, but only 2,000 training images (about 100 epochs)
for seed in [0, 1, 2]:
    for task in TASKS:
        f = f'{CK}{task}_s{seed}_small.pt'
        if os.path.exists(f): continue
        torch.manual_seed(seed); d = data[task]
        idx = torch.tensor(np.random.RandomState(seed).permutation(50000)[:2000])
        x, y = d['xtr'][idx], d['ytr'][idx]
        bb, h = backbone(), nn.Linear(256, 10); bb.load_state_dict(base); bb.eval()
        with torch.no_grad(): fx = bb(x)
        train(nn.Identity(), h, fx, y, 1000, seed + 50, lr=1e-2, bs=256)
        train(bb, h, x, y, 1600, seed + 100, lr=3e-4)
        print('small', task, seed, {k: round(v, 4) for k, v in metrics(logits(bb, h, d['xva']), d['yva']).items()}, flush=True)
        torch.save(dict(bb=bb.state_dict(), head=h.state_dict()), f)

for d in data.values():
    d['xva'], d['yva'] = d['xva'][:2000], d['yva'][:2000]
LAMS = [0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0]


def build(vec):
    bb = backbone(); bb.load_state_dict(unflat(vec, base)); return bb


rows = json.load(open('phase2.json')) if os.path.exists('phase2.json') else []  # resume after restarts
done_ = {(r['setting'], r['seed']) for r in rows if r['kind'] == 'merge' and r['k'] == 4}
for setting, suffix in [('std', 'n1600'), ('small', 'small')]:
    for seed in [0, 1, 2]:
        if (setting, seed) in done_: continue
        ck = {t: torch.load(f'{CK}{t}_s{seed}_{suffix}.pt') for t in TASKS}
        heads = {}
        for t in TASKS:
            heads[t] = nn.Linear(256, 10); heads[t].load_state_dict(ck[t]['head'])
        tau = {t: flat(ck[t]['bb']) - th0 for t in TASKS}
        ft = {}
        for t in TASKS:
            bb = build(th0 + tau[t]); d = data[t]
            lv, lt = logits(bb, heads[t], d['xva']), logits(bb, heads[t], d['xte'])
            T = fit_T(lv, d['yva']); ft[t] = dict(T=T, m=metrics(lt, d['yte']))
            rows.append(dict(kind='ft', setting=setting, seed=seed, task=t, T=T, **ft[t]['m'], ece_T=metrics(lt / T, d['yte'])['ece']))
        for combo in list(itertools.combinations(TASKS, 2)) + [tuple(TASKS)]:
            taus = [tau[t] for t in combo]
            for method in ['avg', 'ta', 'ties', 'dare']:
                lams = [1 / len(combo)] if method == 'avg' else LAMS
                sweep = []
                for lam in lams:
                    bb = build(th0 + merge_vec(taus, 'ta' if method == 'avg' else method, lam, seed))
                    mv = [metrics(logits(bb, heads[t], data[t]['xva']), data[t]['yva']) for t in combo]
                    sweep.append((lam, np.mean([m['acc'] for m in mv]), np.mean([m['nll'] for m in mv])))
                picks = {'acc': max(sweep, key=lambda s: s[1])[0], 'nll': min(sweep, key=lambda s: s[2])[0]}
                for rule, lam in picks.items():
                    if method == 'avg' and rule == 'nll': continue
                    bb = build(th0 + merge_vec(taus, 'ta' if method == 'avg' else method, lam, seed))
                    g = torch.Generator().manual_seed(seed)
                    for t in combo:
                        d = data[t]; lv, lt = logits(bb, heads[t], d['xva']), logits(bb, heads[t], d['xte'])
                        sub = torch.randperm(2000, generator=g)[:100]
                        rows.append(dict(kind='merge', setting=setting, seed=seed, task=t, combo='+'.join(combo), k=len(combo),
                                         method=method, rule=rule, lam=lam, **metrics(lt, d['yte']), ft=ft[t]['m'],
                                         ece_Tft=metrics(lt / ft[t]['T'], d['yte'])['ece'],
                                         ece_T100=metrics(lt / fit_T(lv[sub], d['yva'][sub]), d['yte'])['ece'],
                                         ece_Tval=metrics(lt / fit_T(lv, d['yva']), d['yte'])['ece']))
                print(setting, seed, combo, method, picks, flush=True)
        json.dump(rows, open('phase2.json', 'w'))
print('done')

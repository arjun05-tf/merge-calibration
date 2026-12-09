"""Stage 2: merge backbones (heads stay task-specific), measure calibration on test sets."""
import json, itertools, torch, torch.nn as nn, numpy as np
from common import *

data = load_tasks()
for d in data.values():  # shortcut: 2k val for lambda search/T fits, keeps CPU budget sane
    d['xva'], d['yva'] = d['xva'][:2000], d['yva'][:2000]
base = torch.load(CK + 'base.pt')
th0 = flat(base)
LAMS = [round(l, 2) for l in np.arange(0.1, 1.51, 0.1)]
BUDGETS = [100, 400, 1600]


def build(vec):
    bb = backbone(); bb.load_state_dict(unflat(vec, base)); return bb


@torch.no_grad()
def feat_norm(bb, x):
    bb.eval(); return bb(x[:2000]).norm(dim=1).mean().item()


rows, curves = [], []
for seed in [0, 1, 2]:
    for n in BUDGETS:
        ck = {t: torch.load(f'{CK}{t}_s{seed}_n{n}.pt') for t in TASKS}
        heads = {}
        for t in TASKS:
            h = nn.Linear(256, 10); h.load_state_dict(ck[t]['head']); heads[t] = h
        tau = {t: flat(ck[t]['bb']) - th0 for t in TASKS}
        # individual fine-tuned reference
        ft = {}
        for t in TASKS:
            bb = build(th0 + tau[t]); d = data[t]
            lv, lt = logits(bb, heads[t], d['xva']), logits(bb, heads[t], d['xte'])
            ft[t] = dict(T=fit_T(lv, d['yva']), m=metrics(lt, d['yte']), fn=feat_norm(bb, d['xte']))
            rows.append(dict(kind='ft', seed=seed, n=n, task=t, combo=t, method='ft', lam=None,
                             T=ft[t]['T'], **ft[t]['m'], m_Tft=metrics(lt / ft[t]['T'], d['yte']),
                             fnorm=ft[t]['fn'], tau_norm=tau[t].norm().item()))
        combos = list(itertools.combinations(TASKS, 2)) + [tuple(TASKS)]
        for combo in combos:
            taus = [tau[t] for t in combo]
            for method in ['avg', 'ta', 'ties', 'dare']:
                lams = [1 / len(combo)] if method == 'avg' else LAMS
                best, cache = None, {}
                for lam in lams:
                    vec = merge_vec(taus, 'ta' if method == 'avg' else method, lam, seed)
                    bb = build(th0 + vec)
                    lv = {t: logits(bb, heads[t], data[t]['xva']) for t in combo}
                    mv = {t: metrics(lv[t], data[t]['yva']) for t in combo}
                    va = np.mean([mv[t]['acc'] for t in combo])
                    curves.append(dict(seed=seed, n=n, combo='+'.join(combo), method=method, lam=lam,
                                       val={t: mv[t] for t in combo}))
                    if best is None or va > best[0]:
                        best = (va, lam, vec, lv)
                _, lam, vec, lv = best
                bb = build(th0 + vec)
                g = torch.Generator().manual_seed(seed)
                for t in combo:
                    d = data[t]; lt = logits(bb, heads[t], d['xte'])
                    others = sum(tau[o] for o in combo if o != t)
                    sub = torch.randperm(2000, generator=g)[:100]
                    T100 = fit_T(lv[t][sub], d['yva'][sub])
                    Tfull = fit_T(lv[t], d['yva'])
                    rows.append(dict(
                        kind='merge', seed=seed, n=n, task=t, combo='+'.join(combo), k=len(combo),
                        method=method, lam=lam, **metrics(lt, d['yte']),
                        m_Tft=metrics(lt / ft[t]['T'], d['yte']), m_T100=metrics(lt / T100, d['yte']),
                        m_Tfull=metrics(lt / Tfull, d['yte']), T100=T100, Tfull=Tfull, Tft=ft[t]['T'],
                        ft=ft[t]['m'], fnorm=feat_norm(bb, d['xte']), fnorm_ft=ft[t]['fn'],
                        cos=torch.nn.functional.cosine_similarity(tau[t], others, 0).item(),
                        tau_norm=tau[t].norm().item(), other_norm=others.norm().item(),
                        ckpt_dist=(tau[t] - others).norm().item() if len(combo) == 2 else None,
                        dist_to_ft=(vec - tau[t]).norm().item()))
                print(seed, n, combo, method, lam, round(best[0], 4), flush=True)
        json.dump(dict(rows=rows, curves=curves), open('results.json', 'w'))
print('done')

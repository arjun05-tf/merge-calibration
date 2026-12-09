"""Revision pipeline (v2). Lambda is selected on val[0:1000]; temperatures are fitted on val[1000:2000].
Every merged row also stores the effective step size and the projection onto the task's own vector.

  python rerun.py train   # extra checkpoints: lr variants, LayerNorm and BatchNorm CNNs
  python rerun.py merge <study>   # study in: main, follow, lr, ln, bn   (resumable per seed)
"""
import os, sys, json, itertools, torch, torch.nn as nn, torch.nn.functional as F, numpy as np
from common import load_tasks, metrics, logits, fit_T, merge_vec, TASKS, CK, EXP, backbone

OUT = 'results_v2/'  # read from here by the v2 analysis scripts (run from code/); os.makedirs(OUT, exist_ok=True)
data = load_tasks()
for d in data.values():
    d['xl'], d['yl'] = d['xva'][:1000], d['yva'][:1000]       # lambda selection
    d['xt'], d['yt'] = d['xva'][1000:2000], d['yva'][1000:2000]  # temperature fitting


# ---------- architectures ----------
def make(arch):
    if arch == 'plain':
        return backbone()
    N2 = (lambda c: nn.GroupNorm(1, c)) if arch == 'ln' else nn.BatchNorm2d  # GroupNorm(1, C) = LayerNorm over C,H,W
    N1 = nn.LayerNorm if arch == 'ln' else nn.BatchNorm1d
    return nn.Sequential(
        nn.Conv2d(1, 32, 3, padding=1), N2(32), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(32, 64, 3, padding=1), N2(64), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(64, 128, 3, padding=1), N2(128), nn.ReLU(), nn.AdaptiveAvgPool2d(1), nn.Flatten(),
        nn.Linear(128, 256), N1(256), nn.ReLU())


CKD = {'plain': CK, 'ln': os.path.join(EXP, 'ckpt_ln') + '/', 'bn': os.path.join(EXP, 'ckpt_bn') + '/'}


def pvec(bb):  # float parameters only; BatchNorm running statistics are recomputed, never merged
    return torch.cat([p.detach().flatten() for p in bb.parameters()])


def load_pvec(bb, v):
    i = 0
    for p in bb.parameters():
        p.data.copy_(v[i:i + p.numel()].view_as(p)); i += p.numel()


@torch.no_grad()
def recompute_bn(bb, tasks, n=2000):
    # shortcut: running stats from n training images per merged task, mixed; standard "reset BN" repair
    for m in bb.modules():
        if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d)):
            m.reset_running_stats(); m.momentum = None
    x = torch.cat([data[t]['xtr'][:n] for t in tasks]); x = x[torch.randperm(len(x), generator=torch.Generator().manual_seed(0))]
    bb.train()
    for i in range(0, len(x), 500): bb(x[i:i + 500])
    bb.eval()


@torch.no_grad()
def fnorm(bb, x):
    bb.eval(); return bb(x[:2000]).norm(dim=1).mean().item()


# ---------- training ----------
def train(bb, head, x, y, steps, seed, lr, bs=128, rot=False):
    g = torch.Generator().manual_seed(seed)
    opt = torch.optim.Adam(list(bb.parameters()) + list(head.parameters()), lr=lr); bb.train()
    for _ in range(steps):
        i = torch.randint(0, len(x), (bs,), generator=g); xb, yb = x[i], y[i]
        if rot:
            yb = torch.randint(0, 4, (bs,), generator=g)
            xb = torch.stack([torch.rot90(a, int(k), (1, 2)) for a, k in zip(xb, yb)])
        loss = F.cross_entropy(head(bb(xb)), yb); opt.zero_grad(); loss.backward(); opt.step()


def lpft(arch, base, task, seed, steps, lr, n_img=None):
    torch.manual_seed(seed); d = data[task]
    x, y = d['xtr'], d['ytr']
    if n_img:
        idx = torch.tensor(np.random.RandomState(seed).permutation(50000)[:n_img]); x, y = x[idx], y[idx]
    bb, h = make(arch), nn.Linear(256, 10); bb.load_state_dict(base); bb.eval()
    with torch.no_grad(): fx = torch.cat([bb(x[i:i + 5000]) for i in range(0, len(x), 5000)])
    train(nn.Identity(), h, fx, y, 1000, seed + 50, lr=1e-2, bs=256)
    train(bb, h, x, y, steps, seed + 100, lr=lr)
    return bb, h


def do_train():
    # learning-rate variants at 1600 steps (plain CNN) widen the within-length distance range
    base = torch.load(CK + 'base.pt')
    for lr, tag in [(1e-4, 'lr1e-4'), (1e-3, 'lr1e-3')]:
        for seed in (0, 1, 2):
            for t in TASKS:
                f = f'{CK}{t}_s{seed}_{tag}.pt'
                if os.path.exists(f): continue
                bb, h = lpft('plain', base, t, seed, 1600, lr)
                torch.save(dict(bb=bb.state_dict(), head=h.state_dict()), f); print('trained', f, flush=True)
    if os.environ.get('SKIP_NORM'): return  # norm variants are trained by train_norm.py in the other lane
    # normalisation variants
    for arch in ('ln', 'bn'):
        os.makedirs(CKD[arch], exist_ok=True)
        if not os.path.exists(CKD[arch] + 'base.pt'):
            torch.manual_seed(0); bb, h = make(arch), nn.Linear(256, 4)
            x = torch.cat([data['MNIST']['xtr'], data['FMNIST']['xtr']])
            train(bb, h, x, torch.zeros(len(x)), 4000, 0, lr=1e-3, rot=True)
            torch.save(bb.state_dict(), CKD[arch] + 'base.pt'); print('pretrained', arch, flush=True)
        base = torch.load(CKD[arch] + 'base.pt')
        for seed in (0, 1, 2):
            for t in TASKS:
                f = f'{CKD[arch]}{t}_s{seed}_n1600.pt'
                if os.path.exists(f): continue
                bb, h = lpft(arch, base, t, seed, 1600, 3e-4)
                torch.save(dict(bb=bb.state_dict(), head=h.state_dict()), f); print('trained', f, flush=True)


# ---------- merging ----------
MAIN_GRID = [round(l, 2) for l in np.arange(0.1, 1.51, 0.1)]
FINE_GRID = [0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0]
COARSE_GRID = [0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0]  # shortcut: coarser grid for the add-on studies to fit the CPU budget
STUDIES = {  # name: list of (setting, arch, ckpt suffix, n_steps), combos, grid, rules
    'main': ([(f'n{n}', 'plain', f'n{n}', n) for n in (100, 400, 1600)], 'all', MAIN_GRID, ('acc',)),
    'follow': ([('std', 'plain', 'n1600', 1600), ('small', 'plain', 'small', 1600)], 'all', FINE_GRID, ('acc', 'nll')),
    # lr 3e-4 at 1600 steps is the follow-up 'std' setting, reused rather than recomputed
    'lr': ([('lr1e-4', 'plain', 'lr1e-4', 1600), ('lr1e-3', 'plain', 'lr1e-3', 1600)], 'pairs', COARSE_GRID, ('acc',)),
    'ln': ([('ln', 'ln', 'n1600', 1600)], 'pairs', COARSE_GRID, ('acc',)),
    'bn': ([('bn', 'bn', 'n1600', 1600)], 'pairs', COARSE_GRID, ('acc',)),
}


def run_study(study):
    settings, combos_kind, grid, rules = STUDIES[study]
    for setting, arch, suf, n in settings:
        base_sd = torch.load(CKD[arch] + 'base.pt')
        ref = make(arch); ref.load_state_dict(base_sd); th0 = pvec(ref)
        for seed in (0, 1, 2):
            f = f'{OUT}{study}_{setting}_s{seed}.json'
            if os.path.exists(f): continue
            rows, curves = [], []
            ck = {t: torch.load(f'{CKD[arch]}{t}_s{seed}_{suf}.pt') for t in TASKS}
            heads, src, tau = {}, {}, {}
            for t in TASKS:
                heads[t] = nn.Linear(256, 10); heads[t].load_state_dict(ck[t]['head'])
                bb = make(arch); bb.load_state_dict(ck[t]['bb']); src[t] = bb; tau[t] = pvec(bb) - th0

            def build(vec, tasks):
                bb = make(arch); bb.load_state_dict(base_sd); load_pvec(bb, th0 + vec)
                if arch == 'bn': recompute_bn(bb, tasks)
                bb.eval(); return bb

            ft = {}
            for t in TASKS:
                d = data[t]; bb = src[t]; bb.eval()
                lt, lT = logits(bb, heads[t], d['xte']), logits(bb, heads[t], d['xt'])
                T = fit_T(lT, d['yt']); m = metrics(lt, d['yte'])
                ft[t] = dict(T=T, m=m, fn=fnorm(bb, d['xte']))
                rows.append(dict(kind='ft', study=study, setting=setting, seed=seed, n=n, task=t, T=T, **m,
                                 ece_T=metrics(lt / T, d['yte'])['ece'], fnorm=ft[t]['fn'], tau_norm=tau[t].norm().item()))
            combos = list(itertools.combinations(TASKS, 2)) + ([tuple(TASKS)] if combos_kind == 'all' else [])
            for combo in combos:
                taus = [tau[t] for t in combo]
                for method in ('avg', 'ta', 'ties', 'dare'):
                    lams = [1 / len(combo)] if method == 'avg' else grid
                    sweep = []
                    for lam in lams:
                        bb = build(merge_vec(taus, 'ta' if method == 'avg' else method, lam, seed), combo)
                        mv = {t: metrics(logits(bb, heads[t], data[t]['xl']), data[t]['yl']) for t in combo}
                        sweep.append((lam, np.mean([v['acc'] for v in mv.values()]), np.mean([v['nll'] for v in mv.values()])))
                        curves.append(dict(setting=setting, seed=seed, combo='+'.join(combo), method=method, lam=lam, val=mv))
                    picks = {'acc': max(sweep, key=lambda s: s[1])[0], 'nll': min(sweep, key=lambda s: s[2])[0]}
                    for rule in rules:
                        if method == 'avg' and rule == 'nll': continue
                        lam = picks[rule]
                        vec = merge_vec(taus, 'ta' if method == 'avg' else method, lam, seed)
                        bb = build(vec, combo); g = torch.Generator().manual_seed(seed)
                        for t in combo:
                            d = data[t]; lt, lT = logits(bb, heads[t], d['xte']), logits(bb, heads[t], d['xt'])
                            sub = torch.randperm(1000, generator=g)[:100]
                            T100, Tval = fit_T(lT[sub], d['yt'][sub]), fit_T(lT, d['yt'])
                            others = sum(tau[o] for o in combo if o != t)
                            tn = tau[t].norm().item()
                            rows.append(dict(
                                kind='merge', study=study, setting=setting, seed=seed, n=n, task=t, combo='+'.join(combo),
                                k=len(combo), method=method, rule=rule, lam=lam, **metrics(lt, d['yte']), ft=ft[t]['m'],
                                Tft=ft[t]['T'], T100=T100, Tval=Tval,
                                ece_Tft=metrics(lt / ft[t]['T'], d['yte'])['ece'], ece_T100=metrics(lt / T100, d['yte'])['ece'],
                                ece_Tval=metrics(lt / Tval, d['yte'])['ece'], nll_Tval=metrics(lt / Tval, d['yte'])['nll'],
                                fnorm=fnorm(bb, d['xte']), fnorm_ft=ft[t]['fn'],
                                cos=F.cosine_similarity(tau[t], others, 0).item(), tau_norm=tn, other_norm=others.norm().item(),
                                ckpt_dist=(tau[t] - others).norm().item() if len(combo) == 2 else None,
                                dist_to_ft=(vec - tau[t]).norm().item(),
                                step=vec.norm().item() / tn, proj=(vec @ tau[t]).item() / tn ** 2))
                    print(study, setting, seed, combo, method, picks, flush=True)
            json.dump(dict(rows=rows, curves=curves), open(f, 'w'))


if __name__ == '__main__':
    if sys.argv[1] == 'train': do_train()
    else: run_study(sys.argv[2])

"""Cluster-aware statistics for the revised paper (v2 results).
Clusters are (task set, seed): evaluations that share checkpoints, a seed and a merged backbone are
averaged to one value per cluster before testing. p values come from sign-flip or permutation tests on
cluster values (200,000 draws); 95% CIs from bootstrap over clusters (10,000 draws). Holm over 23 tests."""
import json, glob, itertools, numpy as np
from scipy.stats import spearmanr, rankdata

rng = np.random.default_rng(0)
B_PERM, B_BOOT = 200_000, 10_000


def load(study):
    rows, curves = [], []
    for f in sorted(glob.glob(f'results_v2/{study}_*.json')):
        d = json.load(open(f)); rows += d['rows']; curves += d['curves']
    return rows, curves


MR, MC = load('main'); FR, FC = load('follow')
M = [r for r in MR if r['kind'] == 'merge']; F = [r for r in FR if r['kind'] == 'merge']
TUNED = ('ta', 'ties', 'dare')
dece = lambda r: r['ece'] - r['ft']['ece']


def clusters(rows, f, key=lambda r: (r['combo'], r['seed'])):
    g = {}
    for r in rows: g.setdefault(key(r), []).append(f(r))
    ks = sorted(g); return ks, np.array([np.mean(g[k]) for k in ks])


def signflip(x, alt):
    s = rng.choice([-1, 1], size=(B_PERM, len(x))); null = (s * x).mean(1); obs = x.mean()
    if alt == 'greater': return (np.sum(null >= obs) + 1) / (B_PERM + 1)
    if alt == 'less': return (np.sum(null <= obs) + 1) / (B_PERM + 1)
    return (np.sum(np.abs(null) >= abs(obs)) + 1) / (B_PERM + 1)


def boot_mean(x):
    i = rng.integers(0, len(x), (B_BOOT, len(x))); m = x[i].mean(1); return np.percentile(m, [2.5, 97.5])


def rho(x, y): return spearmanr(x, y).statistic


def perm_rho(x, y, alt):
    obs = rho(x, y); ry = rankdata(y); rx = rankdata(x)
    null = np.array([np.corrcoef(rx, ry[rng.permutation(len(y))])[0, 1] for _ in range(20_000)])
    if alt == 'greater': p = (np.sum(null >= obs) + 1) / (len(null) + 1)
    elif alt == 'less': p = (np.sum(null <= obs) + 1) / (len(null) + 1)
    else: p = (np.sum(np.abs(null) >= abs(obs)) + 1) / (len(null) + 1)
    return obs, p


def boot_rho(x, y):
    x, y = np.asarray(x), np.asarray(y); i = rng.integers(0, len(x), (B_BOOT, len(x)))
    v = [rho(x[j], y[j]) for j in i]; return np.nanpercentile(v, [2.5, 97.5])


def boot_rho_clustered(rows, fx, fy, key):
    ks = sorted({key(r) for r in rows}); by = {k: [r for r in rows if key(r) == k] for k in ks}; out = []
    for _ in range(2000):
        s = [r for k in rng.choice(len(ks), len(ks)) for r in by[ks[k]]]
        out.append(rho([fx(r) for r in s], [fy(r) for r in s]))
    return np.nanpercentile(out, [2.5, 97.5])


def partial_rho(x, y, z):
    rx, ry, rz = rankdata(x), rankdata(y), rankdata(z)
    ex = rx - np.polyval(np.polyfit(rz, rx, 1), rz); ey = ry - np.polyval(np.polyfit(rz, ry, 1), rz)
    return np.corrcoef(ex, ey)[0, 1]


T, out = [], {}


def add(i, desc, eff, ci, p, n, note=''):
    T.append(dict(id=i, desc=desc, effect=float(eff), ci=[float(c) for c in ci], p=float(p), n=n, note=note))


# ---------------- H1 ----------------
for m in ('avg',) + TUNED:
    s = [r for r in M if r['method'] == m]; _, x = clusters(s, dece)
    add('H1', f'dECE>0 {m}', x.mean(), boot_mean(x), signflip(x, 'greater'), len(x),
        f'share of evaluations up {np.mean([dece(r) > 0 for r in s]):.3f}; clusters up {np.mean(x > 0):.3f}; n_eval={len(s)}')
# ---------------- H2 ----------------
s = [r for r in M if r['method'] in TUNED]; _, x = clusters(s, lambda r: r['gap'])
add('H2a', 'tuned gap<0', x.mean(), boot_mean(x), signflip(x, 'less'), len(x), f'share of evaluations g<0 {np.mean([r["gap"] < 0 for r in s]):.3f}')
key4 = lambda r: (r['n'], r['combo'], r['seed'], r['task'])
avg = {key4(r): r['gap'] for r in M if r['method'] == 'avg'}
for m in TUNED:
    s = [r for r in M if r['method'] == m]; _, x = clusters(s, lambda r: avg[key4(r)] - r['gap'])
    add('H2b', f'gap(avg)>gap({m})', x.mean(), boot_mean(x), signflip(x, 'greater'), len(x))
# H2c: steps vs gap(avg); points are (combo, seed, n) means; permute n within each (combo, seed)
s = [r for r in M if r['method'] == 'avg']
pts = {}
for r in s: pts.setdefault((r['combo'], r['seed'], r['n']), []).append(r['gap'])
cl = sorted({(c, sd) for c, sd, _ in pts}); N = (100, 400, 1600)
Y = np.array([[np.mean(pts[(c, sd, n)]) for n in N] for c, sd in cl]); X = np.tile(np.log(N), (len(cl), 1))
obs = rho(X.ravel(), Y.ravel())
null = np.array([rho(np.array([rng.permutation(row) for row in X]).ravel(), Y.ravel()) for _ in range(20_000)])
p = (np.sum(null >= obs) + 1) / (len(null) + 1)
bi = [rho(X[i].ravel(), Y[i].ravel()) for i in rng.integers(0, len(cl), (B_BOOT, len(cl)))]
add('H2c', 'steps vs gap(avg)', obs, np.percentile(bi, [2.5, 97.5]), p, len(cl) * 3, 'within-cluster permutation of length labels')
# ---------------- H3: pair x seed level, 18 points per length ----------------
P = [r for r in M if r['k'] == 2]
for n in N:
    s = [r for r in P if r['n'] == n]; ks, y = clusters(s, dece)
    for feat in ('ckpt_dist', 'cos'):
        xd = {}
        for r in s: xd[(r['combo'], r['seed'])] = r[feat] if feat == 'ckpt_dist' else r['cos']
        x = np.array([xd[k] for k in ks]); o, p = perm_rho(x, y, 'two'); ci = boot_rho(x, y)
        add('H3', f'{feat} ~ dECE ({n})', o, ci, p, len(ks), f'x range {x.min():.2f}-{x.max():.2f}')
        out[f'H3_{feat}_{n}_xrange'] = [float(x.min()), float(x.max())]
# ---------------- H4: tuned, pair x seed level ----------------
cd = lambda r: r['ft']['conf'] - r['conf']; ad = lambda r: r['ft']['acc'] - r['acc']
for n in N:
    s = [r for r in P if r['n'] == n and r['method'] in TUNED]
    ks, y = clusters(s, dece); _, x = clusters(s, cd); _, z = clusters(s, ad)
    o, p = perm_rho(x, y, 'greater'); ci = boot_rho(x, y)
    pr = partial_rho([cd(r) for r in s], [dece(r) for r in s], [ad(r) for r in s])
    add('H4', f'conf drop ~ dECE tuned ({n})', o, ci, p, len(ks), f'eval-level partial rho | acc drop = {pr:.3f}')
    out[f'H4_partial_{n}'] = pr
# partial correlation with clustered bootstrap CI (pooled lengths, tuned pairs)
s = [r for r in P if r['method'] in TUNED]
ks = sorted({(r['n'], r['combo'], r['seed']) for r in s}); by = {k: [r for r in s if (r['n'], r['combo'], r['seed']) == k] for k in ks}
pc = partial_rho([cd(r) for r in s], [dece(r) for r in s], [ad(r) for r in s]); rr = rho([cd(r) for r in s], [dece(r) for r in s])
bs = []
for _ in range(2000):
    ss = [r for k in rng.choice(len(ks), len(ks)) for r in by[ks[k]]]
    bs.append(partial_rho([cd(r) for r in ss], [dece(r) for r in ss], [ad(r) for r in ss]))
out['H4_pooled'] = dict(rho=rr, partial=pc, partial_ci=list(np.percentile(bs, [2.5, 97.5])), rho_accdrop=rho([ad(r) for r in s], [dece(r) for r in s]))
# H4 on small-data follow-up sources (overconfident), tuned pairs, accuracy rule
s = [r for r in F if r['setting'] == 'small' and r['rule'] == 'acc' and r['k'] == 2 and r['method'] in TUNED]
ks, y = clusters(s, dece); _, x = clusters(s, cd)
out['H4_small'] = dict(cluster_rho=rho(x, y), cluster_ci=list(boot_rho(x, y)), eval_rho=rho([cd(r) for r in s], [dece(r) for r in s]),
                       partial=partial_rho([cd(r) for r in s], [dece(r) for r in s], [ad(r) for r in s]))
# ---------------- H5 ----------------
_, x = clusters(M, lambda r: r['ece_Tval'] - r['ft']['ece'])
rec = [(r['ece'] - r['ece_Tval']) / dece(r) for r in M if dece(r) > 0.005]
add('H5', 'ECE(val-T) < ECE(source)', x.mean(), boot_mean(x), signflip(x, 'less'), len(x), f'median share of dECE removed {np.median(rec):.3f} (n={len(rec)})')
# ---------------- H6: follow-up, clusters (setting, combo, seed) ----------------
k5 = lambda r: (r['setting'], r['seed'], r['combo'], r['method'], r['task'])
acc_r = {k5(r): r for r in F if r['rule'] == 'acc' and r['method'] in TUNED}
nll_r = [r for r in F if r['rule'] == 'nll' and r['method'] in TUNED]
_, x = clusters(nll_r, lambda r: r['ece'] - acc_r[k5(r)]['ece'], key=lambda r: (r['setting'], r['combo'], r['seed']))
da = np.array([r['acc'] - acc_r[k5(r)]['acc'] for r in nll_r])
add('H6', 'ECE(NLL-lam) < ECE(acc-lam)', x.mean(), boot_mean(x), signflip(x, 'less'), len(x),
    f'eval-level mean acc change {100 * da.mean():+.3f} pp, min {100 * da.min():+.2f} pp; ties {np.mean([r["lam"] == acc_r[k5(r)]["lam"] for r in nll_r]):.2f}')
out['H6_cells'] = {}
for st in ('std', 'small'):
    for k in (2, 4):
        for m in TUNED:
            a = [acc_r[k5(r)] for r in nll_r if r['setting'] == st and r['k'] == k and r['method'] == m]
            b = [r for r in nll_r if r['setting'] == st and r['k'] == k and r['method'] == m]
            out['H6_cells'][f'{st}_{k}_{m}'] = dict(ece_acc=np.mean([r['ece'] for r in a]), ece_nll=np.mean([r['ece'] for r in b]),
                                                    acc_acc=np.mean([r['acc'] for r in a]), acc_nll=np.mean([r['acc'] for r in b]))


# ---------------- H7: sign rule, by subset ----------------
def rule_rows(rows):
    return [((r['Tft'] < 1) == (r['conf'] - r['ft']['conf'] < 0), r['ece_Tft'] < r['ece'], (r.get('setting'), r['combo'], r['seed'])) for r in rows]


subsets = {'main': rule_rows(M), 'follow_std': rule_rows([r for r in F if r['setting'] == 'std']),
           'follow_small': rule_rows([r for r in F if r['setting'] == 'small'])}
for name, rr_ in subsets.items():
    acc_ = np.mean([p == h for p, h, _ in rr_]); base = max(np.mean([h for _, h, _ in rr_]), 1 - np.mean([h for _, h, _ in rr_]))
    ks = sorted({c for *_, c in rr_}); by = {k: [(p, h) for p, h, c in rr_ if c == k] for k in ks}; diffs = []
    for _ in range(B_BOOT):
        s = [e for k in rng.choice(len(ks), len(ks)) for e in by[ks[k]]]
        hs = np.mean([h for _, h in s]); diffs.append(np.mean([p == h for p, h in s]) - max(hs, 1 - hs))
    diffs = np.array(diffs); p = (np.sum(diffs <= 0) + 1) / (len(diffs) + 1)
    out[f'H7_{name}'] = dict(acc=acc_, base=base, n=len(rr_), clusters=len(ks), diff_ci=list(np.percentile(diffs, [2.5, 97.5])), p=p,
                             wrong_help=int(sum(p_ and not h for p_, h, _ in rr_)), wrong=int(sum(p_ != h for p_, h, _ in rr_)))
    if name == 'follow_small':
        add('H7', 'sign rule > majority (small-data sources)', acc_ - base, np.percentile(diffs, [2.5, 97.5]), p, len(ks), f'acc {acc_:.3f} vs base {base:.3f}, n_eval={len(rr_)}')
# ---------------- H8 ----------------
s = [r for r in F if r['setting'] == 'small' and r['rule'] == 'acc']
for m, alt, lab in [('avg', 'greater', 'Avg raises g'), ('tuned', 'less', 'tuned lower g')]:
    ss = [r for r in s if (r['method'] == 'avg') == (m == 'avg')]; _, x = clusters(ss, lambda r: r['gap'] - r['ft']['gap'])
    add('H8', lab, x.mean(), boot_mean(x), signflip(x, alt), len(x), f'n_eval={len(ss)}')

# Holm
ps = np.array([t['p'] for t in T]); o = np.argsort(ps); run = 0; m_ = len(T)
for r_, i in enumerate(o):
    run = max(run, min(1, (m_ - r_) * ps[i])); T[i]['p_holm'] = run
for t in T:
    print(f"{t['id']:4s} {t['desc']:38s} eff={t['effect']:+.4f} CI=[{t['ci'][0]:+.4f},{t['ci'][1]:+.4f}] p={t['p']:.2e} holm={t['p_holm']:.2e} n={t['n']} {t['note']}")
print(len(T), 'tests')
for k, v in out.items():
    print(k, v)
json.dump(dict(tests=T, extra=out), open('stats_v2.json', 'w'), indent=1, default=float)

"""Two checks the paper does not yet contain, from the stored v2 results.
(a) Does the confidence shift hold per task, or is it driven by the block-shuffled variants?
(b) Does the step-size account extend to the four-task merges, which Figure 3 and the matched-step
    test cover only for pairs?
Cluster level: (task set x seed) means, sign-flip tests, cluster bootstrap CIs. Exploratory."""
import json, glob, numpy as np
rng = np.random.default_rng(7)
R = [r for f in glob.glob('results_v2/main_*.json') for r in json.load(open(f))['rows'] if r['kind'] == 'merge']
TUNED = ('ta', 'ties', 'dare')
dg = lambda r: r['gap'] - r['ft']['gap']


def test(rows, f, key=lambda r: (r['combo'], r['seed'], r['n'])):
    g = {}
    for r in rows: g.setdefault(key(r), []).append(f(r))
    x = np.array([np.mean(v) for v in g.values()])
    s = rng.choice([-1, 1], (200000, len(x)))
    p = (np.sum(np.abs((s * x).mean(1)) >= abs(x.mean())) + 1) / 200001
    b = x[rng.integers(0, len(x), (10000, len(x)))].mean(1)
    return dict(mean=float(x.mean()), ci=[float(v) for v in np.percentile(b, [2.5, 97.5])], p=float(p), clusters=len(x))


out = {}
print('== (a) shift in g per task ==')
for t in ('MNIST', 'FMNIST', 'MNIST-B', 'FMNIST-B'):
    for lab, sel in (('avg', lambda r: r['method'] == 'avg'), ('tuned', lambda r: r['method'] in TUNED)):
        s = [r for r in R if r['task'] == t and sel(r)]
        out[f'task_{t}_{lab}'] = test(s, dg)
        print(f"{t:9s} {lab:5s} {out[f'task_{t}_{lab}']}")

print('\n== (b) step size: pairs vs four-task ==')
for k in (2, 4):
    s = [r for r in R if r['k'] == k]
    for m in ('avg',) + TUNED:
        q = [r for r in s if r['method'] == m]
        out[f'k{k}_{m}'] = dict(proj=float(np.mean([r['proj'] for r in q])), dg=float(np.mean([dg(r) for r in q])),
                                lam=float(np.mean([r['lam'] for r in q])))
        print(k, m, out[f'k{k}_{m}'])
# fit the cubic in proj on pairs only, then see how well it predicts the four-task shifts
P = [r for r in R if r['k'] == 2]; Q = [r for r in R if r['k'] == 4]
xp = np.array([r['proj'] for r in P]); yp = np.array([dg(r) for r in P])
D = lambda x: np.stack([np.ones_like(x), x, x ** 2, x ** 3], 1)
beta, *_ = np.linalg.lstsq(D(xp), yp, rcond=None)
xq = np.array([r['proj'] for r in Q]); yq = np.array([dg(r) for r in Q]); pred = D(xq) @ beta
r2_out = 1 - ((yq - pred) ** 2).mean() / yq.var()
res = {m: float(np.mean([yq[i] - pred[i] for i, r in enumerate(Q) if r['method'] == m])) for m in ('avg',) + TUNED}
out['transfer'] = dict(r2_pairs_on_four=float(r2_out), n_four=len(Q),
                       proj_range_pairs=[float(xp.min()), float(xp.max())],
                       proj_range_four=[float(xq.min()), float(xq.max())],
                       mean_residual_by_method=res)
print('\ncubic fitted on pairs, applied to four-task merges:', out['transfer'])
json.dump(out, open('extra_v2.json', 'w'), indent=1)

# (c) The four-task result above suggests one scalar is not enough. Split the displacement into the
# component along tau_t (proj) and the component orthogonal to it: ||v||^2 = ||tau_t||^2 (step^2),
# parallel length = |proj| ||tau_t||, so orthogonal / ||tau_t|| = sqrt(step^2 - proj^2).
print('\n== (c) parallel vs orthogonal displacement ==')
orth = lambda r: float(np.sqrt(max(r['step'] ** 2 - r['proj'] ** 2, 0)))
for k in (2, 4):
    for m in ('avg',) + TUNED:
        q = [r for r in R if r['k'] == k and r['method'] == m]
        print(k, m, 'proj %.3f orth %.3f dg %+.4f' % (np.mean([r['proj'] for r in q]), np.mean([orth(r) for r in q]), np.mean([dg(r) for r in q])))
# matched-projection counterexample: four-task Avg vs pairwise TA at the same proj, same length and seed
print('\n== (d) matched projection, opposite shift? ==')
for n in (100, 400, 1600):
    a = [r for r in R if r['k'] == 4 and r['method'] == 'avg' and r['n'] == n]
    b = [r for r in R if r['k'] == 2 and r['method'] == 'ta' and r['n'] == n]
    print(n, 'four-task Avg proj %.3f dg %+.4f | pair TA proj %.3f dg %+.4f' % (
        np.mean([r['proj'] for r in a]), np.mean([dg(r) for r in a]),
        np.mean([r['proj'] for r in b]), np.mean([dg(r) for r in b])))
# does proj + orth beat proj alone, pooled over k?
def r2(X, y):
    b, *_ = np.linalg.lstsq(X, y, rcond=None); return 1 - ((y - X @ b) ** 2).mean() / y.var()
x1 = np.array([r['proj'] for r in R]); x2 = np.array([orth(r) for r in R]); y = np.array([dg(r) for r in R])
D1 = np.stack([np.ones_like(x1), x1, x1 ** 2, x1 ** 3], 1)
D2 = np.concatenate([D1, np.stack([x2, x2 ** 2], 1)], 1)
print('\nR2 proj only %.3f | proj + orthogonal %.3f (n=%d, pairs and four-task pooled)' % (r2(D1, y), r2(D2, y), len(R)))

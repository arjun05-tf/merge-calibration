"""Matched-step comparison. For pairs, Avg is Task Arithmetic at lambda = 0.5, so Avg and TA lie on one
one-parameter family. For TIES and DARE we ask whether their validation gap equals that of Task Arithmetic
moved to the same projection onto the task's own vector. TA's projection at lambda is
lambda * (1 + cos(tau_t, tau_o) * ||tau_o|| / ||tau_t||); TA's validation gap is read off its lambda sweep and
interpolated. Residual = method's validation gap minus TA's at the same projection; tested per (length, pair,
seed) cluster with a sign-flip test."""
import json, glob, numpy as np
rng = np.random.default_rng(2)
res = {}
for m in ('avg', 'ties', 'dare'):
    per = {}
    for f in sorted(glob.glob('results_v2/main_*.json')):
        d = json.load(open(f)); C = d['curves']
        for r in d['rows']:
            if r['kind'] != 'merge' or r['k'] != 2 or r['method'] != m: continue
            ta = sorted([(c['lam'], c['val'][r['task']]['gap']) for c in C if c['method'] == 'ta' and c['combo'] == r['combo'] and c['seed'] == r['seed']])
            k = 1 + r['cos'] * r['other_norm'] / r['tau_norm']
            xs, ys = np.array([l * k for l, _ in ta]), np.array([g for _, g in ta])
            if not xs.min() <= r['proj'] <= xs.max(): continue
            g_ta = np.interp(r['proj'], xs, ys)
            g_m = next(c['val'][r['task']]['gap'] for c in C if c['method'] == m and c['combo'] == r['combo'] and c['seed'] == r['seed'] and abs(c['lam'] - r['lam']) < 1e-9)
            per.setdefault((r['n'], r['combo'], r['seed']), []).append(g_m - g_ta)
    x = np.array([np.mean(v) for v in per.values()])
    s = rng.choice([-1, 1], size=(200000, len(x))); null = (s * x).mean(1)
    p = (np.sum(np.abs(null) >= abs(x.mean())) + 1) / 200001
    b = x[rng.integers(0, len(x), (10000, len(x)))].mean(1)
    res[m] = dict(mean=float(x.mean()), ci=[float(v) for v in np.percentile(b, [2.5, 97.5])], p_two_sided=float(p), clusters=len(x), evals=int(sum(len(v) for v in per.values())))
    print(m, res[m])
json.dump(res, open('stepmatch_v2.json', 'w'), indent=1)

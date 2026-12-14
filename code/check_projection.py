"""Check the closed form of the effective step for Avg/TA merges against the stored projections:
pi_t = lam * (1 + cos(tau_t, tau_o) * |tau_o| / |tau_t|), with tau_o the sum of the other task vectors
(paper, Section 4, Metrics, states it for pairs; it holds for any task set).

  python check_projection.py [results_dir]   # default results_v2/
"""
import sys, glob, json, numpy as np

RD = sys.argv[1] if len(sys.argv) > 1 else 'results_v2/'
rows = [r for f in sorted(glob.glob(RD + '*_s[0-9].json')) for r in json.load(open(f))['rows']
        if r['kind'] == 'merge' and r['method'] in ('avg', 'ta')]
err = np.array([abs(r['proj'] - r['lam'] * (1 + r['cos'] * r['other_norm'] / r['tau_norm'])) for r in rows])
out = dict(n=len(rows), max_abs_err=float(err.max()), mean_abs_err=float(err.mean()),
           by_study={s: sum(r['study'] == s for r in rows) for s in sorted({r['study'] for r in rows})},
           by_size={k: sum(r['combo'].count('+') + 1 == k for r in rows) for k in (2, 4)})
print(json.dumps(out, indent=1))
json.dump(out, open('projection_check.json', 'w'), indent=1)

"""Cluster-level (pair x seed) tests of the shift in g for the normalisation variants (exploratory, not in the 23)."""
import json, glob, sys, numpy as np
rng = np.random.default_rng(4); out = {}
for study in sys.argv[1:]:
    R = [r for f in glob.glob(f'results_v2/{study}_*.json') for r in json.load(open(f))['rows'] if r['kind'] == 'merge']
    for lab, sel in (('avg', lambda r: r['method'] == 'avg'), ('tuned', lambda r: r['method'] != 'avg')):
        g = {}
        for r in R:
            if sel(r): g.setdefault((r['combo'], r['seed']), []).append(r['gap'] - r['ft']['gap'])
        x = np.array([np.mean(v) for v in g.values()]); s = rng.choice([-1, 1], (200000, len(x)))
        p = (np.sum(np.abs((s * x).mean(1)) >= abs(x.mean())) + 1) / 200001
        b = x[rng.integers(0, len(x), (10000, len(x)))].mean(1)
        out[f'{study}_{lab}'] = dict(mean=float(x.mean()), ci=[float(v) for v in np.percentile(b, [2.5, 97.5])], p=float(p), n=len(x))
        print(study, lab, out[f'{study}_{lab}'])
json.dump(out, open(f'norm_stats_{"_".join(sys.argv[1:])}.json', 'w'), indent=1)

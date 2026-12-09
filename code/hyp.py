"""Formal tests of hypotheses H1-H8 on the raw per-evaluation results. Holm correction over all tests."""
import json, numpy as np
from scipy.stats import wilcoxon, spearmanr, binomtest, mannwhitneyu

R1 = json.load(open('results.json'))['rows']; M1 = [r for r in R1 if r['kind'] == 'merge']
R2 = json.load(open('phase2.json')); M2 = [r for r in R2 if r['kind'] == 'merge']
FT2 = {(r['setting'], r['seed'], r['task']): r for r in R2 if r['kind'] == 'ft'}
TUNED = ('ta', 'ties', 'dare')
tests = []  # (id, description, statistic, p, n, note)


def add(i, d, stat, p, n, note=''):
    tests.append([i, d, stat, p, n, note])


# H1: merged ECE > source ECE (one-sided paired Wilcoxon), per method, main study
for m in ('avg',) + TUNED:
    s = [r for r in M1 if r['method'] == m]
    d = np.array([r['ece'] - r['ft']['ece'] for r in s])
    add('H1', f'ECE merged > source ({m})', np.median(d), wilcoxon(d, alternative='greater').pvalue, len(s), f'share up {np.mean(d > 0):.3f}')

# H2a: tuned merges are underconfident (sign test on gap < 0), main study
s = [r for r in M1 if r['method'] in TUNED]
k = sum(r['gap'] < 0 for r in s)
add('H2a', 'tuned merges underconfident (gap<0)', k / len(s), binomtest(k, len(s), 0.5, alternative='greater').pvalue, len(s))
# H2b: Avg gap > tuned gap on the same (seed, n, combo, task); paired, TA as the tuned reference
key = lambda r: (r['seed'], r['n'], r['combo'], r['task'])
avg = {key(r): r['gap'] for r in M1 if r['method'] == 'avg'}
for m in TUNED:
    d = np.array([avg[key(r)] - r['gap'] for r in M1 if r['method'] == m])
    add('H2b', f'gap(Avg) > gap({m}), paired', np.median(d), wilcoxon(d, alternative='greater').pvalue, len(d))
# H2c: Avg overconfidence grows with fine-tuning length
s = [r for r in M1 if r['method'] == 'avg']
rho = spearmanr([r['n'] for r in s], [r['gap'] for r in s])
add('H2c', 'gap(Avg) increases with fine-tuning steps', rho.statistic, rho.pvalue / 2 if rho.statistic > 0 else 1 - rho.pvalue / 2, len(s), 'one-sided Spearman')

# H3: geometry predicts dECE within a fixed length (pairs). Expect: not supported.
P = [r for r in M1 if r['k'] == 2]
for n in (100, 400, 1600):
    s = [r for r in P if r['n'] == n]; d = [r['ece'] - r['ft']['ece'] for r in s]
    x = spearmanr([r['ckpt_dist'] for r in s], d); add('H3', f'ckpt distance ~ dECE ({n} steps)', x.statistic, x.pvalue, len(s))
    x = spearmanr([r['cos'] for r in s], d); add('H3', f'tau cosine ~ dECE ({n} steps)', x.statistic, x.pvalue, len(s))

# H4: label-free confidence drop predicts dECE for tuned merges, within each length
for n in (100, 400, 1600):
    s = [r for r in P if r['n'] == n and r['method'] in TUNED]
    x = spearmanr([r['ft']['conf'] - r['conf'] for r in s], [r['ece'] - r['ft']['ece'] for r in s])
    add('H4', f'confidence drop ~ dECE, tuned ({n} steps)', x.statistic, x.pvalue, len(s))

# H5: one refit temperature removes most of the damage: merged ECE after val-T < source raw ECE
d = np.array([r['m_Tfull']['ece'] - r['ft']['ece'] for r in M1])
rec = np.array([(r['ece'] - r['m_Tfull']['ece']) / max(r['ece'] - r['ft']['ece'], 1e-9) for r in M1 if r['ece'] - r['ft']['ece'] > 0.005])
add('H5', 'ECE(merged, val-T) < ECE(source, raw)', np.median(d), wilcoxon(d, alternative='less').pvalue, len(d),
    f'median share of dECE removed {np.median(rec):.3f} (n={len(rec)} with dECE>0.005)')

# H6: NLL-selected lambda lowers ECE vs accuracy-selected lambda (paired, phase 2, tuned)
k2 = lambda r: (r['setting'], r['seed'], r['combo'], r['method'], r['task'])
acc = {k2(r): r for r in M2 if r['rule'] == 'acc' and r['method'] in TUNED}
pairs = [(acc[k2(r)], r) for r in M2 if r['rule'] == 'nll' and r['method'] in TUNED]
d = np.array([b['ece'] - a['ece'] for a, b in pairs]); da = np.array([b['acc'] - a['acc'] for a, b in pairs])
nz = d[d != 0]
add('H6', 'ECE(NLL-lambda) < ECE(acc-lambda)', np.mean(d), wilcoxon(nz, alternative='less').pvalue, len(nz),
    f'{len(d) - len(nz)} ties; mean acc change {100 * da.mean():+.3f} pt, min {100 * da.min():+.2f} pt')

# H7: sign-agreement rule: reusing T_ft helps iff the source temperature corrects in the direction
# the merge moved confidence. Label-free: uses T_ft and the mean-confidence change on unlabeled inputs.
rows = []
for r in M1:
    rows.append((r['Tft'], r['conf'] - r['ft']['conf'], r['m_Tft']['ece'] < r['ece']))
for r in M2:
    f = FT2[(r['setting'], r['seed'], r['task'])]
    rows.append((f['T'], r['conf'] - r['ft']['conf'], r['ece_Tft'] < r['ece']))
pred = [(T < 1) == (dc < 0) for T, dc, _ in rows]  # T<1 sharpens: helps if the merge lost confidence
hit = sum(p == h for p, (_, _, h) in zip(pred, rows)); base = max(np.mean([h for *_, h in rows]), 1 - np.mean([h for *_, h in rows]))
add('H7', 'sign rule predicts whether reusing T_ft helps', hit / len(rows), binomtest(hit, len(rows), base, alternative='greater').pvalue, len(rows),
    f'majority baseline {base:.3f}')

# H8: with overconfident sources the shift direction is unchanged (phase 2, small-data, acc rule)
s = [r for r in M2 if r['setting'] == 'small' and r['rule'] == 'acc']
d = np.array([r['gap'] - r['ft']['gap'] for r in s if r['method'] == 'avg'])
add('H8', 'small-data sources: Avg raises confidence (gap up)', np.median(d), wilcoxon(d, alternative='greater').pvalue, len(d))
d = np.array([r['gap'] - r['ft']['gap'] for r in s if r['method'] in TUNED])
add('H8', 'small-data sources: tuned merges lower confidence (gap down)', np.median(d), wilcoxon(d, alternative='less').pvalue, len(d))

# Holm correction
order = np.argsort([t[3] for t in tests]); m = len(tests); run = 0
for rank, i in enumerate(order):
    run = max(run, min(1, (m - rank) * tests[i][3])); tests[i].append(run)
for t in tests:
    print(f'{t[0]:4s} {t[1]:55s} stat={t[2]:+.4f} p={t[3]:.2e} p_holm={t[6]:.2e} n={t[4]} {t[5]}')
json.dump(tests, open('hyp_results.json', 'w'), indent=1, default=float)

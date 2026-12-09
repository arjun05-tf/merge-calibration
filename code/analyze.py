"""Stage 3: tables, correlations, figures from results.json. Prints every number used in the paper."""
import json, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy.stats import spearmanr

R = json.load(open('results.json')); rows, curves = R['rows'], R['curves']
M = [r for r in rows if r['kind'] == 'merge']
FT = [r for r in rows if r['kind'] == 'ft']
METH = ['avg', 'ta', 'ties', 'dare']
out = {}


def seedstat(sel, f):
    per = [np.mean([f(r) for r in sel if r['seed'] == s]) for s in (0, 1, 2)]
    return np.mean(per), np.std(per)


print('== fine-tuned references (all budgets) ==')
for n in (100, 400, 1600):
    s = [r for r in FT if r['n'] == n]
    print(n, 'acc %.4f ece %.4f gap %+.4f T %.3f taunorm %.2f' % tuple(np.mean([r[k] for r in s]) for k in ('acc', 'ece', 'gap', 'T', 'tau_norm')))

print('\n== Table 1: merged vs fine-tuned, pooled over budgets, mean(std over seeds) ==')
for k in (2, 4):
    for m in METH:
        s = [r for r in M if r['method'] == m and r['k'] == k]
        cells = dict(
            acc_ft=seedstat(s, lambda r: r['ft']['acc']), acc=seedstat(s, lambda r: r['acc']),
            ece_ft=seedstat(s, lambda r: r['ft']['ece']), ece=seedstat(s, lambda r: r['ece']),
            gap=seedstat(s, lambda r: r['gap']), nll_ft=seedstat(s, lambda r: r['ft']['nll']), nll=seedstat(s, lambda r: r['nll']),
            under=(np.mean([r['gap'] < 0 for r in s]), 0), lam=(np.mean([r['lam'] for r in s]), 0))
        out[f'T1_{m}_{k}'] = cells
        print(k, m, len(s), ' '.join(f'{a}={v[0]:.4f}({v[1]:.4f})' for a, v in cells.items()))

print('\n== Recalibration (ECE on test), pooled ==')
for k in (2, 4):
    for m in METH:
        s = [r for r in M if r['method'] == m and r['k'] == k]
        c = {nm: seedstat(s, f) for nm, f in [('raw', lambda r: r['ece']), ('Tft', lambda r: r['m_Tft']['ece']),
                                               ('T100', lambda r: r['m_T100']['ece']), ('Tfull', lambda r: r['m_Tfull']['ece']),
                                               ('nll_raw', lambda r: r['nll']), ('nll_T100', lambda r: r['m_T100']['nll']),
                                               ('acc', lambda r: r['acc'])]}
        c['Tfull_med'] = (np.median([r['Tfull'] for r in s]), 0); c['Tft_med'] = (np.median([r['Tft'] for r in s]), 0)
        c['ft_ece_Tft'] = seedstat([r for r in FT], lambda r: r['m_Tft']['ece'])
        out[f'R_{m}_{k}'] = c
        print(k, m, ' '.join(f'{a}={v[0]:.4f}({v[1]:.4f})' for a, v in c.items()))

print('\n== Predictors of dECE (merged - ft), Spearman, n rows ==')
for label, sel in [('pairs all', [r for r in M if r['k'] == 2]), ('all', M)] + \
        [(f'pairs {m}', [r for r in M if r['k'] == 2 and r['method'] == m]) for m in METH]:
    d = np.array([r['ece'] - r['ft']['ece'] for r in sel])
    feats = dict(cos=[r['cos'] for r in sel], rel_dist=[r['dist_to_ft'] / r['tau_norm'] for r in sel],
                 dist_to_ft=[r['dist_to_ft'] for r in sel], dacc=[r['ft']['acc'] - r['acc'] for r in sel],
                 fnorm_ratio=[r['fnorm'] / r['fnorm_ft'] for r in sel], tau_norm=[r['tau_norm'] for r in sel], dconf=[r['ft']['conf'] - r['conf'] for r in sel])
    if label.startswith('pairs'):
        feats['ckpt_dist'] = [r['ckpt_dist'] for r in sel]
    res = {f: spearmanr(v, d) for f, v in feats.items()}
    out[f'P_{label}'] = {f: (x.statistic, x.pvalue) for f, x in res.items()}
    print(label, len(sel), ' '.join(f'{f}={x.statistic:+.3f}(p={x.pvalue:.1e})' for f, x in res.items()))
    # does geometry add info beyond accuracy loss? rank-residualise on dacc
    from scipy.stats import rankdata
    rd, ra, rr = rankdata(d), rankdata(feats['dacc']), rankdata(feats['rel_dist'])
    res_d = rd - np.polyval(np.polyfit(ra, rd, 1), ra); res_r = rr - np.polyval(np.polyfit(ra, rr, 1), ra)
    pc = np.corrcoef(res_d, res_r)[0, 1]; out[f'PC_{label}'] = pc
    print('   partial rho(dECE, rel_dist | dacc) = %.3f' % pc)

sel = [r for r in M]
print('\nsign of gap after merge: frac underconfident', np.mean([r['gap'] < 0 for r in sel]),
      ' ft frac underconfident', np.mean([r['gap'] < 0 for r in FT]))
print('rho(gap, fnorm_ratio) all merges', spearmanr([r['fnorm'] / r['fnorm_ft'] for r in sel], [r['gap'] for r in sel]))
for m in METH[1:]: print('frac lam at grid min 0.1', m, np.mean([r['lam'] == 0.1 for r in M if r['method'] == m]))
print('median fnorm ratio', np.median([r['fnorm'] / r['fnorm_ft'] for r in sel]))

# ---- lambda curves (val), TA pairs, per budget
print('\n== lambda curves (TA pairs, val) ==')
plt.rcParams.update({'font.size': 8, 'font.family': 'serif', 'font.serif': ['TeX Gyre Termes', 'DejaVu Serif'],
                     'mathtext.fontset': 'stix', 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.titlesize': 8, 'legend.fontsize': 6.5})
fig, ax = plt.subplots(1, 3, figsize=(7, 2.1))
for n, c in zip((100, 400, 1600), ('#9ecae1', '#4292c6', '#08306b')):
    cs = [x for x in curves if x['method'] == 'ta' and x['n'] == n and x['combo'].count('+') == 1]
    lams = sorted({x['lam'] for x in cs})
    agg = {k: [np.mean([np.mean([v[k] for v in x['val'].values()]) for x in cs if x['lam'] == l]) for l in lams] for k in ('acc', 'ece', 'gap')}
    for a, k in zip(ax, ('acc', 'ece', 'gap')):
        a.plot(lams, agg[k], color=c, marker='o', ms=2, lw=1, label=f'{n} steps')
    ia, ie = int(np.argmax(agg['acc'])), int(np.argmin(agg['ece']))
    out[f'L_{n}'] = dict(lam_acc=lams[ia], lam_ece=lams[ie], ece_at_acc=agg['ece'][ia], ece_min=agg['ece'][ie],
                        acc_at_acc=agg['acc'][ia], acc_at_ece=agg['acc'][ie], gap_at_acc=agg['gap'][ia])
    print(n, out[f'L_{n}'])
for a, t in zip(ax, ('accuracy', 'ECE', 'confidence $-$ accuracy')):
    a.set_xlabel(r'$\lambda$'); a.set_title(t); a.grid(alpha=.3)
ax[2].axhline(0, color='k', lw=.6); ax[0].legend(frameon=False, fontsize=6)
plt.tight_layout(); plt.savefig('../paper/fig_lambda.pdf')

# ---- scatter: dECE vs checkpoint distance (pairs) and vs label-free confidence drop
fig, ax = plt.subplots(2, 1, figsize=(3.4, 4.3))
cols = dict(avg='#1b9e77', ta='#d95f02', ties='#7570b3', dare='#e7298a')
for m in METH:
    s = [r for r in M if r['method'] == m and r['k'] == 2]
    ax[0].scatter([r['ckpt_dist'] for r in s], [r['ece'] - r['ft']['ece'] for r in s], s=5, alpha=.6, color=cols[m], label=m.upper() if m != 'avg' else 'Avg')
    ax[1].scatter([r['ft']['conf'] - r['conf'] for r in s], [r['ece'] - r['ft']['ece'] for r in s], s=5, alpha=.6, color=cols[m])
ax[0].set_xlabel(r'checkpoint distance $\|\theta_a-\theta_b\|_2$'); ax[1].set_xlabel('mean confidence drop (label-free)')
for a in ax: a.set_ylabel(r'$\Delta$ECE'); a.grid(alpha=.3)
ax[0].legend(frameon=False, fontsize=6, markerscale=2)
plt.tight_layout(); plt.savefig('../paper/fig_scatter.pdf')
json.dump(out, open('summary.json', 'w'), indent=1, default=float)

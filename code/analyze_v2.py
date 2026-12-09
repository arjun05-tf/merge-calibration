"""Builds every table (as LaTeX rows in ../paper/tables/) and Figures 2-3 from the v2 results, and prints
the numbers quoted in the text. Run after rerun.py, stats_v2.py, stepmatch_v2.py and selective_v2.py."""
import json, glob, os, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy.stats import spearmanr

TD = '../paper/tables/'; os.makedirs(TD, exist_ok=True)
METH = ['avg', 'ta', 'ties', 'dare']; NAME = dict(avg='Avg', ta='TA', ties='TIES', dare='DARE')
TUNED = ('ta', 'ties', 'dare')


def load(study):
    R, C = [], []
    for f in sorted(glob.glob(f'results_v2/{study}_*.json')):
        d = json.load(open(f)); R += d['rows']; C += d['curves']
    return R, C


def seedstat(sel, f):
    per = [np.mean([f(r) for r in sel if r['seed'] == s]) for s in (0, 1, 2) if any(r['seed'] == s for r in sel)]
    return np.mean(per), np.std(per)


def fmt(v, d=3, sign=False):
    s = f'{v:+.{d}f}' if sign else f'{v:.{d}f}'
    return s.replace('-', '$-$').replace('+', '$+$') if sign else s


NUM = {}
MR, MC = load('main'); M = [r for r in MR if r['kind'] == 'merge']; FTm = [r for r in MR if r['kind'] == 'ft']
FR, FC = load('follow'); F = [r for r in FR if r['kind'] == 'merge']; FTf = [r for r in FR if r['kind'] == 'ft']

# ---------- sources ----------
for n in (100, 400, 1600):
    s = [r for r in FTm if r['n'] == n]
    NUM[f'src_{n}'] = {k: float(np.mean([r[k] for r in s])) for k in ('acc', 'ece', 'gap', 'nll', 'T', 'tau_norm', 'ece_T')}
NUM['src_all'] = {k: seedstat(FTm, lambda r: r[k]) for k in ('acc', 'ece', 'nll')}
NUM['src_all']['under'] = float(np.mean([r['gap'] < 0 for r in FTm])); NUM['src_all']['ece_T'] = float(np.mean([r['ece_T'] for r in FTm]))
NUM['src_all']['T_med'] = float(np.median([r['T'] for r in FTm]))

# ---------- Table: main ----------
L = []
for k in (2, 4):
    for m in METH:
        s = [r for r in M if r['k'] == k and r['method'] == m]
        c = {x: seedstat(s, lambda r, x=x: r[x]) for x in ('acc', 'ece', 'nll', 'gap')}
        under = np.mean([r['gap'] < 0 for r in s]); lam = np.mean([r['lam'] for r in s]); up = np.mean([r['ece'] > r['ft']['ece'] for r in s])
        NUM[f'main_{k}_{m}'] = dict(**{x: c[x][0] for x in c}, under=under, lam=lam, up=up)
        L.append(f"{k} & {NAME[m]} & {lam:.2f} & {c['acc'][0]:.3f} ({c['acc'][1]:.3f}) & {c['ece'][0]:.3f} ({c['ece'][1]:.3f}) & "
                 f"{c['nll'][0]:.3f} ({c['nll'][1]:.3f}) & {fmt(c['gap'][0], sign=True)} ({c['gap'][1]:.3f}) & {100 * up:.0f}\\% & {100 * under:.0f}\\% \\\\")
    if k == 2: L.append('\\midrule')
open(TD + 'main.tex', 'w').write('\n'.join(L) + '\n')

# ---------- Table: by length ----------
L = []
for n in (100, 400, 1600):
    s0 = NUM[f'src_{n}']; cells = []
    for m in METH:
        s = [r for r in M if r['n'] == n and r['method'] == m]
        e, g = np.mean([r['ece'] for r in s]), np.mean([r['gap'] for r in s]); NUM[f'len_{n}_{m}'] = dict(ece=e, gap=g)
        cells.append(f"{e:.3f} ({fmt(g, sign=True)})")
    L.append(f"{n} & {s0['tau_norm']:.2f} & {s0['ece']:.3f} ({fmt(s0['gap'], sign=True)}) & " + ' & '.join(cells) + ' \\\\')
open(TD + 'length.tex', 'w').write('\n'.join(L) + '\n')

# ---------- Table: repair (main) ----------
L = []
for k in (2, 4):
    for m in METH:
        s = [r for r in M if r['k'] == k and r['method'] == m]
        c = {x: seedstat(s, lambda r, x=x: r[x]) for x in ('ece', 'ece_Tft', 'ece_T100', 'ece_Tval')}
        medT = np.median([r['Tval'] for r in s]); NUM[f'rep_{k}_{m}'] = dict(**{x: c[x][0] for x in c}, medT=medT)
        L.append(f"{k} & {NAME[m]} & {c['ece'][0]:.3f} & {c['ece_Tft'][0]:.3f} & {c['ece_T100'][0]:.3f} ({c['ece_T100'][1]:.3f}) & {c['ece_Tval'][0]:.3f} & {medT:.2f} \\\\")
    if k == 2: L.append('\\midrule')
open(TD + 'repair.tex', 'w').write('\n'.join(L) + '\n')

# ---------- Table: follow-up (pairs and four-task) ----------
key = lambda r: (r['setting'], r['seed'], r['combo'], r['method'], r['task'])
nll = {key(r): r for r in F if r['rule'] == 'nll'}
L = []
for st, lab in (('std', 'Standard'), ('small', 'Small-data')):
    src = [r for r in FTf if r['setting'] == st]
    NUM[f'fsrc_{st}'] = dict(acc=np.mean([r['acc'] for r in src]), ece=np.mean([r['ece'] for r in src]), gap=np.mean([r['gap'] for r in src]),
                             over=np.mean([r['gap'] > 0 for r in src]), T_med=np.median([r['T'] for r in src]))
    for k in (2, 4):
        for m in METH:
            s = [r for r in F if r['setting'] == st and r['k'] == k and r['method'] == m and r['rule'] == 'acc']
            v = dict(acc=np.mean([r['acc'] for r in s]), ece=np.mean([r['ece'] for r in s]), gap=np.mean([r['gap'] for r in s]),
                     Tft=np.mean([r['ece_Tft'] for r in s]), Tval=np.mean([r['ece_Tval'] for r in s]),
                     under=np.mean([r['gap'] < 0 for r in s]), lam_min=np.mean([r['lam'] == 0.02 for r in s]))
            if m != 'avg':
                v['nll_ece'] = np.mean([nll[key(r)]['ece'] for r in s]); v['nll_acc'] = np.mean([nll[key(r)]['acc'] for r in s])
            NUM[f'fol_{st}_{k}_{m}'] = v
            first = f"{lab}, $|S|{{=}}{k}$" if m == 'avg' else ''
            L.append(f"{first} & {NAME[m]} & {v['acc']:.3f} & {v['ece']:.3f} & {fmt(v['gap'], sign=True)} & "
                     f"{'n/a' if m == 'avg' else f'{v["nll_ece"]:.3f}'} & {v['Tft']:.3f} & {v['Tval']:.3f} \\\\")
        L.append('\\midrule')
open(TD + 'follow.tex', 'w').write('\n'.join(L[:-1]) + '\n')

# ---------- Table: normalisation control ----------
L = []
for study, setting, lab in (('follow', 'std', 'None'), ('ln', 'ln', 'LayerNorm'), ('bn', 'bn', 'BatchNorm$^\\dagger$')):
    R, _ = load(study)
    if not R: continue
    src = [r for r in R if r['kind'] == 'ft' and r['setting'] == setting]
    mm = [r for r in R if r['kind'] == 'merge' and r['setting'] == setting and r['k'] == 2 and r['rule'] == 'acc']
    NUM[f'norm_{setting}_src'] = dict(acc=np.mean([r['acc'] for r in src]), ece=np.mean([r['ece'] for r in src]), gap=np.mean([r['gap'] for r in src]))
    L.append(f"{lab} & source & {NUM[f'norm_{setting}_src']['acc']:.3f} & {NUM[f'norm_{setting}_src']['ece']:.3f} & {fmt(NUM[f'norm_{setting}_src']['gap'], sign=True)} & 1.00 \\\\")
    for m in METH:
        s = [r for r in mm if r['method'] == m]
        v = dict(acc=np.mean([r['acc'] for r in s]), ece=np.mean([r['ece'] for r in s]), gap=np.mean([r['gap'] for r in s]),
                 fr=np.median([r['fnorm'] / r['fnorm_ft'] for r in s]), dg=np.mean([r['gap'] - r['ft']['gap'] for r in s]),
                 under=np.mean([r['gap'] < 0 for r in s]))
        NUM[f'norm_{setting}_{m}'] = v
        L.append(f" & {NAME[m]} & {v['acc']:.3f} & {v['ece']:.3f} & {fmt(v['gap'], sign=True)} & {v['fr']:.2f} \\\\")
    L.append('\\midrule')
open(TD + 'norm.tex', 'w').write('\n'.join(L[:-1]) + '\n')

# ---------- Table: human-review routing ----------
if os.path.exists('selective_v2.json'):
    S = json.load(open('selective_v2.json')); L = []
    for (study, setting, lab) in (('main', 'n1600', 'Standard'), ('follow', 'small', 'Small-data')):
        for k in (2,):
            for m in METH:
                s = [r for r in S if r['study'] == study and r['setting'] == setting and r['k'] == k and r['method'] == m]
                v = {x: np.mean([r[f'{x}_0.02'] for r in s], 0) for x in ('src', 'reuse', 'refit', 'reuseT')}
                NUM[f'sel_{setting}_{m}'] = {x: list(map(float, y)) for x, y in v.items()}
                for risk in (0.01, 0.05):
                    NUM[f'sel_{setting}_{m}_{risk}'] = {x: list(map(float, np.mean([r[f'{x}_{risk}'] for r in s], 0))) for x in ('src', 'reuse', 'refit', 'reuseT')}
                first = lab if m == 'avg' else ''
                L.append(f"{first} & {NAME[m]} & {100 * v['src'][0]:.1f} / {100 * v['src'][1]:.1f} & {100 * v['reuse'][0]:.1f} / {100 * v['reuse'][1]:.1f} & "
                         f"{100 * v['reuseT'][0]:.1f} / {100 * v['reuseT'][1]:.1f} & {100 * v['refit'][0]:.1f} / {100 * v['refit'][1]:.1f} \\\\")
            L.append('\\midrule')
    open(TD + 'routing.tex', 'w').write('\n'.join(L[:-1]) + '\n')

# ---------- Table: hypothesis tests (old vs new) ----------
ST = json.load(open('stats_v2.json')); T = ST['tests']


def grp(i): return [t for t in T if t['id'] == i]


def pfmt(p):
    if p >= 0.01: return f'{p:.2f}'
    e = int(np.floor(np.log10(p))); return f'{p / 10 ** e:.1f}{{\\times}}10^{{{e}}}'


def verdict(ts): return 'supported' if all(t['p_holm'] < 0.05 for t in ts) else ('partly' if any(t['p_holm'] < 0.05 for t in ts) else 'not supported')


OLD = dict(H1='supported', H2a='supported', H2b='supported', H2c='supported', H3='not supported', H4='supported',
           H5='supported', H6='supported', H7='supported', H8='supported')
DESC = dict(H1='ECE merged $>$ source, sign-flip ($\\times$4 methods)', H2a='Tuned merges have $g<0$, sign-flip',
            H2b='$g$(Avg) $>$ $g$(tuned), sign-flip ($\\times$3)', H2c='Length vs.\\ $g$(Avg), within-cluster permutation',
            H3='Distance, cosine vs.\\ $\\Delta$ECE at fixed length ($\\times$6, two-sided)', H4='Confidence drop vs.\\ $\\Delta$ECE, tuned, fixed length ($\\times$3)',
            H5='ECE(merged, val-$T$) $<$ ECE(source), sign-flip', H6='ECE(NLL-$\\lambda$) $<$ ECE(acc-$\\lambda$), sign-flip [follow-up]',
            H7='Sign rule vs.\\ majority, small-data sources, cluster bootstrap', H8='$g$ shift: Avg up, tuned down, sign-flip [small-data] ($\\times$2)')
L, CMP = [], []
for i in ('H1', 'H2a', 'H2b', 'H2c', 'H3', 'H4', 'H5', 'H6', 'H7', 'H8'):
    ts = grp(i); ncl = ts[0]['n']
    if len(ts) == 1:
        t = ts[0]; eff = f"{fmt(t['effect'], 3, True)} [{fmt(t['ci'][0], 3, True)}, {fmt(t['ci'][1], 3, True)}]"; ph = f"${pfmt(t['p_holm'])}$"
    else:
        lo, hi = min(t['effect'] for t in ts), max(t['effect'] for t in ts)
        eff = f"{fmt(lo, 3, True)} to {fmt(hi, 3, True)}"
        pl, phh = min(t['p_holm'] for t in ts), max(t['p_holm'] for t in ts)
        ph = f"${pfmt(pl)}$" if np.isclose(pl, phh) else f"${pfmt(pl)}$ to ${pfmt(phh)}$"
    L.append(f"{i} & {DESC[i]} & {ncl} & {eff} & {ph} & {verdict(ts)} \\\\")
    CMP.append(f"| {i} | {OLD[i]} | {verdict(ts)} | {eff.replace('$', '')} | {ph.replace('$', '').replace('{\\times}', ' x ')} |")
open(TD + 'hyp.tex', 'w').write('\n'.join(L) + '\n')
open('hyp_compare.md', 'w').write('| ID | v1 verdict | v2 verdict | v2 effect [95% CI] | v2 Holm p |\n|---|---|---|---|---|\n' + '\n'.join(CMP) + '\n')
NUM['verdicts'] = {i: verdict(grp(i)) for i in OLD}

# ---------- Figure: lambda curves (TA pairs, lambda-split validation) ----------
plt.rcParams.update({'font.size': 8, 'font.family': 'serif', 'font.serif': ['TeX Gyre Termes', 'DejaVu Serif'],
                     'mathtext.fontset': 'stix', 'axes.spines.top': False, 'axes.spines.right': False, 'axes.titlesize': 8, 'legend.fontsize': 6.5})
fig, ax = plt.subplots(1, 3, figsize=(7, 2.1))
for n, c in zip((100, 400, 1600), ('#9ecae1', '#4292c6', '#08306b')):
    cs = [x for x in MC if x['method'] == 'ta' and x['setting'] == f'n{n}' and x['combo'].count('+') == 1]
    lams = sorted({x['lam'] for x in cs})
    agg = {k: [np.mean([np.mean([v[k] for v in x['val'].values()]) for x in cs if x['lam'] == l]) for l in lams] for k in ('acc', 'ece', 'gap')}
    for a, k in zip(ax, ('acc', 'ece', 'gap')): a.plot(lams, agg[k], color=c, marker='o', ms=2, lw=1, label=f'{n} steps')
    ia, ie = int(np.argmax(agg['acc'])), int(np.argmin(agg['ece']))
    zero = next((f'{lams[j]:.1f}-{lams[j + 1]:.1f}' for j in range(len(lams) - 1) if agg['gap'][j] < 0 <= agg['gap'][j + 1]), None)
    NUM[f'lam_{n}'] = dict(lam_acc=lams[ia], lam_ece=lams[ie], ece_at_acc=agg['ece'][ia], ece_min=agg['ece'][ie], acc_at_acc=agg['acc'][ia],
                          acc_at_ece=agg['acc'][ie], zero=zero, monotone=bool(np.all(np.diff(agg['gap']) > 0)))
for a, t in zip(ax, ('accuracy', 'ECE', 'confidence $-$ accuracy')): a.set_xlabel(r'$\lambda$'); a.set_title(t); a.grid(alpha=.3)
ax[2].axhline(0, color='k', lw=.6); ax[0].legend(frameon=False)
plt.tight_layout(); plt.savefig('../paper/fig_lambda.pdf'); plt.close()

# ---------- Figure: geometry vs dECE at the pair x seed level, with the learning-rate range ----------
fig, ax = plt.subplots(1, 2, figsize=(7, 2.4))
P = [r for r in M if r['k'] == 2]
for n, c in zip((100, 400, 1600), ('#9ecae1', '#4292c6', '#08306b')):
    g = {}
    for r in P:
        if r['n'] == n: g.setdefault((r['combo'], r['seed']), []).append(r)
    ax[0].scatter([v[0]['ckpt_dist'] for v in g.values()], [np.mean([x['ece'] - x['ft']['ece'] for x in v]) for v in g.values()], s=12, color=c, label=f'{n} steps, lr 3e-4')
LRR = []
for st, lr in (('lr1e-4', '1e-4'), ('lr1e-3', '1e-3')):
    R, _ = load('lr'); s = [r for r in R if r['kind'] == 'merge' and r['setting'] == st]
    if not s: continue
    g = {}
    for r in s: g.setdefault((r['combo'], r['seed']), []).append(r)
    ax[0].scatter([v[0]['ckpt_dist'] for v in g.values()], [np.mean([x['ece'] - x['ft']['ece'] for x in v]) for v in g.values()], s=12, marker='^',
                  color='#e6550d' if st == 'lr1e-3' else '#fdae6b', label=f'1600 steps, lr {lr}')
ax[0].set_xlabel(r'checkpoint distance $\|\theta_a-\theta_b\|_2$ (pair $\times$ seed)'); ax[0].set_ylabel(r'$\Delta$ECE (pair $\times$ seed mean)')
ax[0].legend(frameon=False, fontsize=5.5); ax[0].grid(alpha=.3)
g = {}
for r in P:
    if r['method'] in TUNED: g.setdefault((r['n'], r['combo'], r['seed']), []).append(r)
for n, c in zip((100, 400, 1600), ('#9ecae1', '#4292c6', '#08306b')):
    vs = [v for k, v in g.items() if k[0] == n]
    ax[1].scatter([np.mean([x['ft']['conf'] - x['conf'] for x in v]) for v in vs], [np.mean([x['ece'] - x['ft']['ece'] for x in v]) for v in vs], s=12, color=c)
ax[1].set_xlabel('mean confidence drop, tuned merges (no labels)'); ax[1].grid(alpha=.3)
plt.tight_layout(); plt.savefig('../paper/fig_scatter.pdf'); plt.close()

# ---------- widened range test (1600 steps, three learning rates, pair x seed level) ----------
R, _ = load('lr')
pts = []
for st, rows in (('lr3e-4', [r for r in F if r['setting'] == 'std' and r['k'] == 2 and r['rule'] == 'acc']),
                 ('lr1e-4', [r for r in R if r['kind'] == 'merge' and r['setting'] == 'lr1e-4']),
                 ('lr1e-3', [r for r in R if r['kind'] == 'merge' and r['setting'] == 'lr1e-3'])):
    g = {}
    for r in rows: g.setdefault((r['combo'], r['seed']), []).append(r)
    pts += [(st, v[0]['ckpt_dist'], v[0]['cos'], np.mean([x['ece'] - x['ft']['ece'] for x in v])) for v in g.values()]
if len({p[0] for p in pts}) == 3:
    rng = np.random.default_rng(3); x = np.array([p[1] for p in pts]); cz = np.array([p[2] for p in pts]); y = np.array([p[3] for p in pts])
    out = {}
    for nm, xv in (('dist', x), ('cos', cz)):
        o = spearmanr(xv, y).statistic; null = [spearmanr(xv, rng.permutation(y)).statistic for _ in range(20000)]
        bi = [spearmanr(xv[i], y[i]).statistic for i in rng.integers(0, len(y), (5000, len(y)))]
        out[nm] = dict(rho=o, p=(np.sum(np.abs(null) >= abs(o)) + 1) / 20001, ci=list(np.nanpercentile(bi, [2.5, 97.5])))
    # within each learning rate too
    for st in ('lr1e-4', 'lr3e-4', 'lr1e-3'):
        q = [p for p in pts if p[0] == st]; out[f'within_{st}'] = spearmanr([p[1] for p in q], [p[3] for p in q]).statistic
        out[f'range_{st}'] = [min(p[1] for p in q), max(p[1] for p in q)]; out[f'dece_{st}'] = float(np.mean([p[3] for p in q]))
    NUM['lr_range'] = out

json.dump(NUM, open('numbers_v2.json', 'w'), indent=1, default=float)
for k, v in NUM.items(): print(k, v)

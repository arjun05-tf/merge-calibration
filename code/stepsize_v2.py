"""Change 3: is the confidence shift set by the effective step size rather than by the merge method?
For every merged evaluation: proj = <theta_S - theta_0, tau_t> / ||tau_t||^2 (how far the merge moves along the
task's own fine-tuning direction) and step = ||theta_S - theta_0|| / ||tau_t||. We regress the shift
dg = g(merged) - g(source) on a cubic in the step measure, with and without method indicators, and test the
method term by permuting method labels within (length, pair, seed, task) blocks."""
import json, glob, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt

rng = np.random.default_rng(1)
rows = [r for f in sorted(glob.glob('results_v2/main_*.json')) for r in json.load(open(f))['rows'] if r['kind'] == 'merge']
P = [r for r in rows if r['k'] == 2]
METH = ['avg', 'ta', 'ties', 'dare']
y = np.array([r['gap'] - r['ft']['gap'] for r in P])
meth = np.array([METH.index(r['method']) for r in P])
blocks = np.array([hash((r['n'], r['combo'], r['seed'], r['task'])) for r in P])
res = {}


def r2(X, y):
    b, *_ = np.linalg.lstsq(X, y, rcond=None); e = y - X @ b; return 1 - e.var() / y.var(), b


def design(x, m=None):
    cols = [np.ones_like(x), x, x ** 2, x ** 3]
    if m is not None: cols += [(m == j).astype(float) for j in (1, 2, 3)]
    return np.stack(cols, 1)


for name in ('proj', 'step'):
    x = np.array([r[name] for r in P])
    r_base, b0 = r2(design(x), y); r_full, b1 = r2(design(x, meth), y)
    obs = r_full - r_base; null = []
    for _ in range(2000):
        mp = meth.copy()
        for blk in np.unique(blocks):
            i = np.where(blocks == blk)[0]; mp[i] = rng.permutation(mp[i])
        null.append(r2(design(x, mp), y)[0] - r_base)
    p = (np.sum(np.array(null) >= obs) + 1) / (len(null) + 1)
    resid = y - design(x) @ b0
    res[name] = dict(r2_step_only=r_base, r2_with_method=r_full, delta_r2=obs, p_method=p,
                     mean_resid={m: float(resid[meth == j].mean()) for j, m in enumerate(METH)},
                     range={m: [float(x[meth == j].min()), float(x[meth == j].max())] for j, m in enumerate(METH)},
                     r2_method_only=r2(np.stack([np.ones_like(x)] + [(meth == j).astype(float) for j in (1, 2, 3)], 1), y)[0])
    print(name, {k: v for k, v in res[name].items()})

plt.rcParams.update({'font.size': 8, 'font.family': 'serif', 'font.serif': ['TeX Gyre Termes', 'DejaVu Serif'],
                     'mathtext.fontset': 'stix', 'axes.spines.top': False, 'axes.spines.right': False, 'legend.fontsize': 6.5})
cols = dict(avg='#1b9e77', ta='#d95f02', ties='#7570b3', dare='#e7298a')
fig, a = plt.subplots(1, 1, figsize=(3.4, 2.5))
x = np.array([r['proj'] for r in P])
for j, m in enumerate(METH):
    a.scatter(x[meth == j], y[meth == j], s=5, alpha=.6, color=cols[m], label=m.upper() if m != 'avg' else 'Avg')
xs = np.linspace(x.min(), x.max(), 200); _, b0 = r2(design(x), y); a.plot(xs, design(xs) @ b0, 'k-', lw=1)
a.axhline(0, color='k', lw=.5, ls=':'); a.grid(alpha=.3)
a.set_xlabel(r'effective step $\pi_t=\langle\theta_S-\theta_0,\tau_t\rangle/\|\tau_t\|^2$')
a.set_ylabel(r'$g_{\mathrm{merged}}-g_{\mathrm{source}}$'); a.legend(frameon=False, markerscale=2)
plt.tight_layout(); plt.savefig('../paper/fig_stepsize.pdf')
json.dump(res, open('stepsize_v2.json', 'w'), indent=1, default=float)

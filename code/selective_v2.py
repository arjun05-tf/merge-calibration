"""Human-review routing after merging (selective prediction).
A deployed recognizer auto-accepts a prediction when its confidence is at least t and sends the rest to a
person. t is set on the *source* model's calibration split (val[1000:2000]) so that at most RISK of the
auto-accepted predictions are wrong. We then ask what happens on the test set when the same t is used for
the merged model: the realised error among accepted predictions (risk) and the automation rate (coverage).
Compared against re-choosing t on the merged model's own calibration split."""
import sys, json, glob, itertools, torch, torch.nn as nn, numpy as np
sys.argv = ['x', 'none']
from rerun import data, make, pvec, load_pvec, recompute_bn, CKD, STUDIES
from common import logits, merge_vec, TASKS, fit_T

RISKS = (0.01, 0.02, 0.05)
import os; TEST = os.environ.get('TEST') == '1'


def thr_for_risk(conf, correct, risk):
    o = np.argsort(-conf); c = conf[o]; err = np.cumsum(1 - correct[o]) / np.arange(1, len(c) + 1)
    ok = np.where(err <= risk)[0]
    return c[ok.max()] if len(ok) else 1.01  # lowest threshold whose accepted set meets the risk target


def sel(conf, correct, t):
    a = conf >= t; cov = a.mean()
    return float(cov), float(1 - correct[a].mean()) if a.any() else 0.0


def probs(bb, h, x, T=1.0):
    z = logits(bb, h, x) / T; p = z.softmax(1); c, pr = p.max(1); return c.numpy(), pr.numpy()


out = []
for study, settings in [('main', STUDIES['main'][0]), ('follow', STUDIES['follow'][0])]:
    for setting, arch, suf, n in settings:
        base_sd = torch.load(CKD[arch] + 'base.pt'); ref = make(arch); ref.load_state_dict(base_sd); th0 = pvec(ref)
        for seed in (0, 1, 2):
            f = f'results_v2/{study}_{setting}_s{seed}.json'
            if TEST and (study, setting, seed) != ('main', 'n100', 0): continue
            if (study, setting) not in (('main', 'n1600'), ('follow', 'small')): continue  # shortcut: the two settings reported in the routing table
            rows = [r for r in json.load(open(f))['rows'] if r['kind'] == 'merge' and r['rule'] == 'acc' and r['k'] == 2]  # pairs only
            ck = {t: torch.load(f'{CKD[arch]}{t}_s{seed}_{suf}.pt') for t in TASKS}
            heads, tau, src = {}, {}, {}
            for t in TASKS:
                heads[t] = nn.Linear(256, 10); heads[t].load_state_dict(ck[t]['head'])
                bb = make(arch); bb.load_state_dict(ck[t]['bb']); bb.eval(); src[t] = bb; tau[t] = pvec(bb) - th0
            srcinfo = {}
            for t in TASKS:
                d = data[t]; cv, pv = probs(src[t], heads[t], d['xt']); ct, pt = probs(src[t], heads[t], d['xte'])
                okv, okt = (pv == d['yt'].numpy()).astype(float), (pt == d['yte'].numpy()).astype(float)
                srcinfo[t] = {r: thr_for_risk(cv, okv, r) for r in RISKS}
                srcinfo[t]['test'] = {r: sel(ct, okt, srcinfo[t][r]) for r in RISKS}
            done = set()
            for r in rows:
                key = (r['combo'], r['method'])
                if key in done: continue
                done.add(key); combo = r['combo'].split('+')
                bb = make(arch); bb.load_state_dict(base_sd)
                load_pvec(bb, th0 + merge_vec([tau[t] for t in combo], 'ta' if r['method'] == 'avg' else r['method'], r['lam'], seed))
                if arch == 'bn': recompute_bn(bb, combo)
                bb.eval()
                for t in combo:
                    d = data[t]; rr = next(x for x in rows if x['combo'] == r['combo'] and x['method'] == r['method'] and x['task'] == t)
                    cv, pv = probs(bb, heads[t], d['xt']); ct, pt = probs(bb, heads[t], d['xte'])
                    cTt, pTt = probs(bb, heads[t], d['xte'], rr['Tval'])
                    okv, okt = (pv == d['yt'].numpy()).astype(float), (pt == d['yte'].numpy()).astype(float)
                    rec = dict(study=study, setting=setting, seed=seed, combo=r['combo'], k=len(combo), method=r['method'], task=t)
                    for risk in RISKS:
                        tsrc = srcinfo[t][risk]
                        rec[f'src_{risk}'] = srcinfo[t]['test'][risk]                      # source model, its own threshold
                        rec[f'reuse_{risk}'] = sel(ct, okt, tsrc)                            # merged model, source threshold
                        rec[f'refit_{risk}'] = sel(ct, okt, thr_for_risk(cv, okv, risk))     # merged model, own threshold
                        rec[f'reuseT_{risk}'] = sel(cTt, okt, tsrc)                          # merged + refit temperature, source threshold
                    out.append(rec)
            print(study, setting, seed, len(out), flush=True)
json.dump(out, open('selective_test.json' if TEST else 'selective_v2.json', 'w'))

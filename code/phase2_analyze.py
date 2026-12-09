import json, numpy as np
R = json.load(open('phase2.json'))
FT = [r for r in R if r['kind'] == 'ft']; M = [r for r in R if r['kind'] == 'merge']


def ss(sel, f):
    per = [np.mean([f(r) for r in sel if r['seed'] == s]) for s in (0, 1, 2) if any(r['seed'] == s for r in sel)]
    return np.mean(per), np.std(per)


for st in ('std', 'small'):
    f = [r for r in FT if r['setting'] == st]
    print(f'== {st}: ft acc %.4f ece %.4f gap %+.4f nll %.4f ece_T %.4f T_med %.3f over %.2f n=%d' % (
        np.mean([r['acc'] for r in f]), np.mean([r['ece'] for r in f]), np.mean([r['gap'] for r in f]),
        np.mean([r['nll'] for r in f]), np.mean([r['ece_T'] for r in f]), np.median([r['T'] for r in f]),
        np.mean([r['gap'] > 0 for r in f]), len(f)))
    for k in (2, 4):
        for m in ('avg', 'ta', 'ties', 'dare'):
            for rule in ('acc', 'nll'):
                s = [r for r in M if r['setting'] == st and r['k'] == k and r['method'] == m and r['rule'] == rule]
                if not s: continue
                c = {n: ss(s, fn) for n, fn in [('acc', lambda r: r['acc']), ('ece', lambda r: r['ece']), ('nll', lambda r: r['nll']),
                                                 ('gap', lambda r: r['gap']), ('Tft', lambda r: r['ece_Tft']),
                                                 ('T100', lambda r: r['ece_T100']), ('Tval', lambda r: r['ece_Tval'])]}
                print(k, m, rule, len(s), ' '.join(f'{a}={v[0]:.4f}({v[1]:.4f})' for a, v in c.items()),
                      'under=%.2f lam=%.3f lam@0.02=%.2f' % (np.mean([r['gap'] < 0 for r in s]), np.mean([r['lam'] for r in s]),
                                                            np.mean([r['lam'] == 0.02 for r in s])))

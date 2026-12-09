import torch, torch.nn as nn, torch.nn.functional as F, numpy as np, gzip

import os; torch.set_num_threads(int(os.environ.get("THREADS", 2)))
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
D = os.environ.get('DATA_DIR', os.path.join(ROOT, 'data')) + '/'
EXP = os.environ.get('EXP_DIR', ROOT)
CK = os.path.join(EXP, 'ckpt2') + '/'
TASKS = ['MNIST', 'FMNIST', 'MNIST-B', 'FMNIST-B']


def _load(p, split):
    pre = {'train': 'train', 'test': 't10k'}[split]
    x = np.frombuffer(gzip.open(f'{D}{p}-{pre}-images-idx3-ubyte.gz').read(), np.uint8, offset=16).reshape(-1, 1, 28, 28)
    y = np.frombuffer(gzip.open(f'{D}{p}-{pre}-labels-idx1-ubyte.gz').read(), np.uint8, offset=8)
    return torch.tensor(x, dtype=torch.float32) / 255, torch.tensor(y, dtype=torch.long)


def block_shuffle(x, seed):
    # fixed permutation of the 16 7x7 blocks: keeps local strokes, destroys global layout
    perm = torch.tensor(np.random.RandomState(seed).permutation(16))
    n = x.shape[0]
    b = x.view(n, 1, 4, 7, 4, 7).permute(0, 1, 2, 4, 3, 5).reshape(n, 1, 16, 7, 7)[:, :, perm]
    return b.view(n, 1, 4, 4, 7, 7).permute(0, 1, 2, 4, 3, 5).reshape(n, 1, 28, 28)


def load_tasks():
    out = {}
    for name, src, shuf in [('MNIST', 'mnist', None), ('FMNIST', 'fashion', None),
                            ('MNIST-B', 'mnist', 11), ('FMNIST-B', 'fashion', 12)]:
        xtr, ytr = _load(src, 'train'); xte, yte = _load(src, 'test')
        if shuf is not None:
            xtr, xte = block_shuffle(xtr, shuf), block_shuffle(xte, shuf)
        idx = torch.tensor(np.random.RandomState(0).permutation(60000))
        tr, va = idx[:50000], idx[50000:]
        out[name] = dict(xtr=xtr[tr], ytr=ytr[tr], xva=xtr[va], yva=ytr[va], xte=xte, yte=yte)
    return out


def backbone():
    return nn.Sequential(
        nn.Conv2d(1, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d(1), nn.Flatten(),
        nn.Linear(128, 256), nn.ReLU())


@torch.no_grad()
def logits(bb, head, x, bs=2000):
    bb.eval()
    return torch.cat([head(bb(x[i:i + bs])) for i in range(0, len(x), bs)])


def metrics(lg, y, nbins=15):
    p = lg.softmax(1); conf, pred = p.max(1); correct = (pred == y).float()
    ece = 0.0
    edges = torch.linspace(0, 1, nbins + 1)
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            ece += m.float().mean().item() * abs(conf[m].mean().item() - correct[m].mean().item())
    return dict(acc=correct.mean().item(), ece=ece, nll=F.cross_entropy(lg, y).item(),
                gap=(conf.mean() - correct.mean()).item(), conf=conf.mean().item())


TGRID = torch.exp(torch.linspace(-2, 2, 161))


def fit_T(lg, y):
    nll = torch.stack([F.cross_entropy(lg / t, y) for t in TGRID])
    return TGRID[nll.argmin()].item()


# ---- merging on flattened backbone task vectors ----
def flat(sd):
    return torch.cat([v.flatten() for v in sd.values()])


def unflat(vec, ref):
    out, i = {}, 0
    for k, v in ref.items():
        out[k] = vec[i:i + v.numel()].view_as(v); i += v.numel()
    return out


def merge_vec(taus, method, lam, seed=0):
    T = torch.stack(taus)
    if method == 'ta':
        return lam * T.sum(0)
    if method == 'dare':
        g = torch.Generator().manual_seed(seed)
        mask = (torch.rand(T.shape, generator=g) > 0.9).float()
        return lam * (T * mask / 0.1).sum(0)
    if method == 'ties':
        k = int(0.2 * T.shape[1])
        thr = T.abs().kthvalue(T.shape[1] - k, dim=1, keepdim=True).values
        Tt = T * (T.abs() > thr)
        sign = torch.sign(Tt.sum(0))
        agree = (torch.sign(Tt) == sign) & (Tt != 0)
        merged = (Tt * agree).sum(0) / agree.sum(0).clamp(min=1)
        return lam * merged
    raise ValueError(method)


if __name__ == '__main__':
    # self-checks
    x = torch.arange(784.).view(1, 1, 28, 28)
    assert torch.equal(block_shuffle(x, 0).sort(-1).values.flatten().sort().values, x.flatten())
    t = [torch.tensor([1., -2., 3.]), torch.tensor([1., 2., -1.])]
    assert torch.allclose(merge_vec(t, 'ta', 0.5), torch.tensor([1., 0., 1.]))
    lg = torch.tensor([[10., 0.], [10., 0.]]); y = torch.tensor([0, 1])
    m = metrics(lg, y); assert abs(m['acc'] - 0.5) < 1e-6 and m['ece'] > 0.49
    print('ok')

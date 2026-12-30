"""Offline time-conditional discriminator for XYZ. Input is geometry only."""
import numpy as np
from scipy.spatial import cKDTree
import torch
from torch import nn

TIMES = (40, 60, 80, 100, 120)
PAIRS = ((0, 1), (2, 1), (0, 2))  # 0 generated, 1 corrupted, 2 real clean
NAMES = ('generated_target', 'clean_target', 'generated_clean')
SEED = 20261228


def features(raw, schedule, seed, limit=256):
    x = np.unique(np.asarray(raw, dtype=np.float64), axis=0)
    if x.ndim != 2 or x.shape[1] != 3 or min(len(x), limit) < 9 or not np.isfinite(x).all():
        raise ValueError('Expected at least nine unique finite XYZ points')
    rng = np.random.default_rng(seed)
    y = x[rng.choice(len(x), min(len(x), limit), replace=False)]
    y -= y.mean(0)
    y /= np.sqrt(np.mean(y**2))
    rows = []
    for t, (alpha, sigma) in zip(TIMES, schedule, strict=True):
        z = alpha*y + sigma*rng.standard_normal(y.shape)
        z -= z.mean(0)
        dist = cKDTree(z).query(z, k=[2,5,9])[0]
        d = np.column_stack([np.linalg.norm(z, axis=1), dist])
        eig = np.linalg.eigvalsh(z.T@z/len(z))
        rows.append(np.r_[d.mean(0), d.std(0), np.quantile(d, [.05,.5,.95], axis=0).ravel(), eig, t/500])
    result = np.asarray(rows, dtype=np.float32)
    assert result.shape == (5,24) and np.isfinite(result).all()
    return result


def design(generated, target, indices, kinds, schedule, stride, split):
    """Same identity, n and t distribution across classes, independent Gaussian draws."""
    rows = []
    for i in indices:
        for j, kind in enumerate(kinds):
            limit = (24,64,128,256,256,256)[(i+j)%6]
            samples = (generated[i], target[kind][i], target['original'][i])
            assert min(len(np.unique(x,axis=0)) for x in samples) >= limit
            rows.append([features(x,schedule,[SEED,stride,split,i,j,k],limit)
                         for k,x in enumerate(samples)])
    return np.array(rows).reshape(len(indices),len(kinds),3,len(TIMES),24)


def model():
    return nn.Sequential(nn.Linear(24,32), nn.SiLU(), nn.Linear(32,32), nn.SiLU(), nn.Linear(32,1))


def fit(data, pair):
    torch.manual_seed(SEED)
    a = torch.from_numpy(data[:,:,list(pair)]).permute(2,0,1,3,4).reshape(2,-1,24)
    n = a.shape[1]
    y = torch.arange(2,dtype=a.dtype).repeat_interleave(n)
    a = a.reshape(-1,24)
    mean, scale = a.mean(0), a.std(0).clamp_min(1e-6)
    a = (a-mean)/scale
    net = model()
    optimizer = torch.optim.Adam(net.parameters(),lr=.003)
    losses = []
    for _ in range(10):
        total = 0.
        for idx in torch.randperm(len(y)).split(64):
            loss = nn.functional.binary_cross_entropy_with_logits(net(a[idx])[:,0],y[idx])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item()*len(idx)
        losses.append(total/len(y))
    assert np.isfinite(losses).all()
    return net.eval().requires_grad_(False), mean, scale, losses


@torch.no_grad()
def scores(fit_result, data):
    net, mean, scale, _ = fit_result
    a = torch.as_tensor(data)
    p = torch.sigmoid(net((a-mean)/scale)[...,0]).numpy()
    assert np.isfinite(p).all() and np.all((p>=0)&(p<=1))
    return p


def choose(p):
    if p.shape[-1] != len(TIMES) or not np.isfinite(p).all() or not np.all((p>=0)&(p<=1)):
        raise ValueError('Bad time scores')
    hit = p <= .5
    first = hit.argmax(axis=-1)
    missing = ~hit.any(axis=-1)
    return np.where(missing, TIMES.index(80), first), missing

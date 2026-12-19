"""Exploratory fixed 50/50 average of unadapted and zero-start probabilities. No weight search."""
from pathlib import Path
from zipfile import ZipFile
import io
import json
import sys

import numpy as np

from knowledge.evidence.scan_development_20261219.compare import ROOT, EXTRA, load, v


def predictions(logits):
    source, *late = v.g.probabilities(logits)
    zero = np.mean(late,axis=0)
    return np.stack([source,zero,(source+zero)/2]).argmax(-1)


def collect(root, panel):
    cfg,original = load(root,panel)
    folder = ROOT if panel=='pilot' else ROOT/panel
    receipt = json.loads((folder/'receipt.json').read_bytes())
    pick = [cfg['views'][0].index(k) for k in ('source','zero_20','zero_10','zero_0')]
    result = {}
    with ZipFile(root/receipt['local']) as z:
        for k in (EXTRA if panel=='completion' else cfg['conditions']):
            entries = []
            for i in range(0,len(cfg['ids']),32):
                with np.load(io.BytesIO(v.g.checked(z.read,f'{k}_0_{i:02}.npz')),allow_pickle=False) as b:
                    entries.append(np.stack([predictions(x[pick])==b['labels'] for x in b['logits']]))
            scores = np.concatenate(entries,axis=-1)
            for j,h in enumerate(v.HEADS):
                for r,arm in enumerate(('source','zero')):
                    np.testing.assert_array_equal(scores[j,r],original[k,h,arm,0])
                result[k,h] = scores[j]
    return cfg,result


def report(root, panel):
    cfg,data = collect(root,'pilot' if panel=='matched' else panel)
    groups = {k:[k] for k in cfg['conditions']}
    kinds = cfg['conditions'][1:]
    groups.update(noise=v.NOISE,other6=[k for k in kinds if k not in v.NOISE],all10=kinds)
    if panel=='matched':
        other,more = collect(root,'completion')
        if any(cfg[k]!=other[k] for k in ('ids','heads','states','policy','labels_sha')):
            raise ValueError('Mismatched inputs or classifiers')
        data.update(more)
        groups.update({k:[k] for k in EXTRA})
        groups.update(all15=kinds+list(EXTRA),other11=groups['other6']+list(EXTRA))
    n = len(cfg['ids'])
    draws = np.random.default_rng(20261219).integers(n,size=(10000,n))
    rows = []
    for h in v.HEADS:
        for group,conditions in groups.items():
            src,zero,mix = np.stack([data[k,h] for k in conditions],1)
            recovered = (src & ~zero & mix).sum()
            surrendered = (~src & zero & ~mix).sum()
            lost = (src & zero & ~mix).sum()
            other = (~src & ~zero & mix).sum()
            if lost or recovered+other-surrendered!=mix.sum()-zero.sum():
                raise ValueError('Source control does not reconcile')
            pp = (mix.astype(float)-zero).mean(0)*100
            lo,hi = np.quantile(pp[draws].mean(1),[.025,.975])
            rows.append(dict(panel=panel,head=h,group=group,n=src.size,source=src.sum(),zero=zero.sum(),
                             mix=mix.sum(),regained_source=recovered,lost_corrections=surrendered,
                             new_correct=other,lost_both_correct=lost,mix_pp_vs_zero=pp.mean(),lo=lo,hi=hi))
    return v.g.csv_bytes(rows).replace(b'\r\n',b'\n')


if __name__=='__main__':
    root,panel,dest = sys.argv[1:]
    if panel not in ('matched','repeat','pilot'):
        raise ValueError('Unsupported input')
    summary = report(Path(root),panel)
    with Path(dest).open('xb') as f:
        f.write(summary)

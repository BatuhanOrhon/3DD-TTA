"""Count decision transitions on a verified training pilot. Fractions use all seeds equally."""
import io

import numpy as np

from knowledge.evidence.scan_development_20261219 import pilot as v


GROUPS = dict(original=['original'], noise=v.NOISE, other=[c for c in v.KINDS[1:] if c not in v.NOISE],
              all10=v.KINDS[1:], rotation=['rotation'], background=['background'])
if v.PANEL=='deformation':
    GROUPS = dict(original=['original'],deformations=v.KINDS[1:])


def transitions(read):
    cfg, panel = v.read_panel(read)
    rows = []
    for h in v.HEADS:
        for group, kinds in GROUPS.items():
            def stack(key):
                return np.stack([[panel[c,h,key,s] for c in kinds] for s in v.SEEDS])

            source = stack('source')
            first_loss = source & ~stack('pre80')
            for arm, early in [('d','post80'), ('half','half80')]:
                post = stack(early)
                final = stack(arm)
                term = stack(arm+'_0')
                lost = source & ~final
                fixed = ~source & final
                if first_loss.shape!=lost.shape or int((~lost & source).sum()+fixed.sum())!=final.sum():
                    raise ValueError('Inconsistent counts')
                rows.append(dict(run_id=cfg['run_id'], head=h, group=group, arm=arm, n=source.size,
                    source=source.sum(), miss_pre80=first_loss.sum(), recovered_after_first=(first_loss & post).sum(),
                    miss_after_first=(source & ~post).sum(), recovered_by_pm=(first_loss & final).sum(),
                    miss_pre80_and_pm=(first_loss & lost).sum(), lost_final=lost.sum(), fixed_final=fixed.sum(),
                    t20=stack(arm+'_20').sum(), t10=stack(arm+'_10').sum(), t0=term.sum(), pm=final.sum(),
                    fixed_vs_t0=(~term & final).sum(), lost_vs_t0=(term & ~final).sum(),
                    sd_pp=100*final.mean((1,2)).std(ddof=1) if len(v.SEEDS)>1 else ''))
    return v.g.csv_bytes(rows).replace(b'\r\n',b'\n')

def zero_pairs(read):
    """A single fixed prediction, paired with every seed of the stochastic comparators."""
    cfg, panel = v.read_panel(read)
    draws = np.random.default_rng(20261219).integers(len(v.IDS),size=(10000,len(v.IDS)))
    rows = []
    for h in v.HEADS:
        for group, kinds in GROUPS.items():
            zero = np.stack([panel[c,h,'zero',0] for c in kinds])
            for ref in ('cf30','half','zero_off'):
                seeds = (0,) if ref=='zero_off' else v.SEEDS
                b = np.stack([[panel[c,h,ref,s] for c in kinds] for s in seeds])
                d = zero.astype(float)-b
                pp = 100*d.mean((0,1))
                lo,hi = np.quantile(pp[draws].mean(1),[.025,.975])
                rows.append(dict(run_id=cfg['run_id'],head=h,group=group,arm='zero',reference=ref,
                    objects=len(v.IDS),fixed_predictions=zero.size,comparisons=d.size,
                    fixes=(d>0).sum(),losses=(d<0).sum(),pp=pp.mean(),lo=lo,hi=hi))
    return v.g.csv_bytes(rows).replace(b'\r\n',b'\n')


def seed_check(read):
    """Compare three classification calls with different diffusion costs."""
    cfg, panel = v.read_panel(read)
    labels = np.empty(len(v.IDS), dtype=int)
    pooled = {}
    for seed, kind, take, name in v.schedule():
        with np.load(io.BytesIO(v.g.checked(read,name)),allow_pickle=False) as row:
            labels[take] = row['labels']
            scores = row['logits']
        for h, logits in zip(v.HEADS, scores):
            for arm in ('d_0','cf30'):
                probs = v.g.probabilities(logits[v.views(seed).index(arm)])
                pooled.setdefault((kind,h,arm),np.zeros((len(labels),15)))[take] += probs
    rows = []
    draws = np.random.default_rng(20261219).integers(len(labels),size=(10000,len(labels)))
    for h in v.HEADS:
        for group, kinds in GROUPS.items():
            def single(arm):
                return np.stack([[panel[k,h,arm,s] for k in kinds] for s in v.SEEDS])
            def vote(arm):
                return np.stack([pooled[k,h,arm].argmax(-1)==labels for k in kinds])

            source = single('source')
            source_ok = source.all(0)
            d = single('d')
            cf = single('cf30')
            pre = single('pre80')
            losses = (~d).sum(0)
            d3 = vote('d_0')
            delta = 100*(d3-d.mean(0)).mean(0)
            lo,hi = np.quantile(delta[draws].mean(1),[.025,.975])
            rows.append(dict(run_id=cfg['run_id'],head=h,group=group,n=source_ok.size,
                source_all_correct=source_ok.sum(),source_correctness_varies=(source.any(0) & ~source_ok).sum(),
                loss_once=(source_ok & (losses==1)).sum(),loss_twice=(source_ok & (losses==2)).sum(),
                loss_thrice=(source_ok & (losses==3)).sum(),
                persistent_pre80=(source_ok & ~pre.any(0)).sum(),
                persistent_pre80_and_d=(source_ok & ~pre.any(0) & ~d.any(0)).sum(),
                persistent_d_and_cf_saved=(source_ok & ~d.any(0) & cf.all(0)).sum(),
                d_pm=d.mean(),d_terminal_three=d3.mean(),effect_pp=delta.mean(),lo=lo,hi=hi,
                cf30=cf.mean(),cf30_three=vote('cf30').mean()))
    return v.g.csv_bytes(rows).replace(b'\r\n',b'\n')

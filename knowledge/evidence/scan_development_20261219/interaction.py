"""Measure the unobserved factorial cell on the original 60 development rows only."""
import io
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np

from knowledge.evidence.scan_development_20261219 import pilot as v
from knowledge.evidence.scan_development_20261219.transitions import GROUPS


REFERENCE = '8e333271f9c6410fe4699757d5d4061d496b7936929844a2d4d6e5813a59a77d'


def compare(cfg, panel, joint):
    draws = np.random.default_rng(20261219).integers(len(v.IDS),size=(10000,len(v.IDS)))
    groups = {k:[k] for k in v.KINDS}
    groups.update(GROUPS)
    rows = []
    for h in v.HEADS:
        for group, kinds in groups.items():
            def scores(arm):
                if arm=='joint':
                    return np.stack([joint[k,h,arm,0] for k in kinds]).astype(float)
                seeds = [0] if arm=='zero' else v.SEEDS
                return np.stack([[panel[k,h,arm,s] for k in kinds] for s in seeds]).mean(0)
            both = scores('joint')
            zero = scores('zero')
            deltas = dict(interaction=both-zero-(scores('half')-scores('d')),
                          vs_zero=both-zero,vs_source=both-scores('source'),vs_cf30=both-scores('cf30'))
            for contrast,delta in deltas.items():
                pp = 100*delta.mean(0)
                lo,hi = np.quantile(pp[draws].mean(1),[.025,.975])
                rows.append(dict(run_id=cfg['run_id'],head=h,group=group,contrast=contrast,n=both.size,
                    accuracy=both.mean(),zero_accuracy=zero.mean(),fixed_vs_zero=(both>zero).sum(),
                    lost_vs_zero=(both<zero).sum(),pp=pp.mean(),lo=lo,hi=hi))
    return {'summary.csv':v.g.csv_bytes([r for r in rows if r['group'] in GROUPS]),
            'per_corruption.csv':v.g.csv_bytes([r for r in rows if r['group'] in v.KINDS])}


def recount(read, archive):
    if v.g.report.file_sha(archive)!=REFERENCE or len(v.IDS)!=60:
        raise ValueError('Require the original verified 60-object pilot')
    cfg, joint = v.read_panel(read,joint_reference=REFERENCE)
    with ZipFile(archive) as z:
        old, panel = v.read_panel(z.read)
        for key in ('data','states','batch','geometry_batch','policy','retained_displacement'):
            if cfg[key]!=old[key]:
                raise ValueError('Changed pilot configuration '+key)
        for _,_,_,name in v.schedule([0]):
            with np.load(io.BytesIO(v.g.checked(read,name)),allow_pickle=False) as new, \
                    np.load(io.BytesIO(v.g.checked(z.read,name)),allow_pickle=False) as prior:
                for key in ('raw_sha','ids','labels'):
                    if not np.array_equal(new[key],prior[key]):
                        raise ValueError('Input mismatch '+key)
                if not np.array_equal(new['logits'][:,0].argmax(-1),prior['logits'][:,0].argmax(-1)):
                    raise ValueError('Changed source prediction')
    return compare(cfg,panel,joint)


if __name__=='__main__':
    dest,digest,deadline,reference = sys.argv[1:]
    out = Path(dest)
    pilot = Path(reference)
    if v.g.report.file_sha(pilot)!=REFERENCE or len(v.IDS)!=60:
        raise ValueError('Invalid reference archive')
    v.run(out,digest,float(deadline),joint_reference=REFERENCE)
    for name,body in recount(lambda n:(out/n).read_bytes(),pilot).items():
        v.g.store.sealed(out/name,body)
    print('PILOT_VERIFIED',out.name,flush=True)

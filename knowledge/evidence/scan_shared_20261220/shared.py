"""Complete five missing conditions in the 120-row cohort with the frozen priors."""
import sys
from pathlib import Path

from knowledge.evidence.scan_adapt_20261220 import experiment as e
from knowledge.evidence.scan_priors_20261220 import priors
from knowledge.evidence.scan_priors_20261220.priors import (
    ARMS, METRICS, VIEWS, compare, item, prepare, states, validate)

DIR = 'scan_shared_20261220'
CONTROL = 'repeat_rotation_00.npz'
EXTRA = ('background','shear','cutout','density','density_inc')
COMMON = tuple(e.a.v.metadata('repeat')['conditions'])


def config(rid,digest,boot):
    if set(COMMON)!=set(e.a.KINDS['repeat']) | set(EXTRA) or set(EXTRA) & set(e.a.KINDS['repeat']):
        raise ValueError('The additional five conditions must complete the ten corruptions')
    cfg = priors.config(rid,digest,boot)
    cfg.update(conditions={'repeat':EXTRA},reference_block=CONTROL)
    return cfg


def groups():
    kinds = {k:(k,) for k in COMMON}
    kinds.update(extra5=EXTRA,other6=EXTRA+('rotation',),noise4=e.a.v.NOISE,
                 all10=tuple(k for k in COMMON if k!='original'))
    return kinds


if __name__=='__main__':
    dest,package,machine,limit,prior = sys.argv[1:]
    e.execute(Path(dest),package,machine,int(limit),Path(prior),sys.modules[__name__])

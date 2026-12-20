"""Hold voxel pooling fixed and repeat with native and deterministic LION corrections."""
import sys
from functools import partial
from pathlib import Path

from knowledge.evidence.scan_voxel_20261220 import voxel
from knowledge.evidence.scan_voxel_20261220.voxel import (
    ARMS, METRICS, PASSES, VIEWS, compare, prepare, states, validate)

DIR = 'scan_scd_20261220'
item = partial(voxel.item,correction=True)


def config(rid,digest,boot):
    cfg = voxel.config(rid,digest,boot)
    cfg['rule'] = 'Ordered voxel pooling throughout. Native LION correction twice, deterministic twice.'
    return cfg


if __name__=='__main__':
    dest,package,machine,limit,prior = sys.argv[1:]
    voxel.p.e.execute(Path(dest),package,machine,int(limit),Path(prior),sys.modules[__name__])

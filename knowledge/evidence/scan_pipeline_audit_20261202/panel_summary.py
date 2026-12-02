"""Recount the locked, balanced, paired PointDA diagnostic from its 320 predictions."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ARMS = ('raw', 'center', 'scale', 'center_scale')


def summarize(rows):
    assert len(rows)==320
    result = {}
    for d in ('modelnet','shapenet'):
        by_arm = {arm:sorted((r for r in rows if r['arm']==arm and r['direction']==d),
                              key=lambda r:(int(r['label']), int(r['id']))) for arm in ARMS}
        ref = by_arm['raw']
        labels = np.array([int(r['label']) for r in ref])
        assert len(ref)==len(set(r['id'] for r in ref))==40 and np.array_equal(np.bincount(labels),np.full(10,4))
        ref_ids = [r['id'] for r in ref]
        seed_sha = [r['noise_sha256'] for r in ref]
        assert len(set(seed_sha))==40
        raw = np.array([int(r['pm']) for r in ref])
        source = np.array([int(r['source']) for r in ref])
        source_ref = np.array([int(r['archive_source']) for r in ref])
        cuda = np.array([int(r['archive_raw']) for r in ref])
        result[d] = dict(n=len(raw), source_correct=int((source==labels).sum()),
                archive_source_correct=int((source_ref==labels).sum()), source_argmax_agreement=int((source==source_ref).sum()),
                archive_raw_correct=int((cuda==labels).sum()), local_vs_archive_raw_top1=int((raw==cuda).sum()), arms={})
        for arm, members in by_arm.items():
            assert [r['id'] for r in members]==ref_ids and [r['noise_sha256'] for r in members]==seed_sha
            pred = np.array([int(r['pm']) for r in members])
            ok = pred==labels
            base = raw==labels
            delta = ok.astype(int) - base.astype(int)
            rng = np.random.default_rng(20261202)
            # Four selected objects per class. Resample paired objects within each of the ten fixed classes.
            sample = np.zeros(20000)
            for label in range(10):
                sample += rng.choice(delta[labels==label],size=(20000,4)).sum(1)
            result[d]['arms'][arm] = dict(correct=int(ok.sum()), repairs_vs_raw=int((ok & ~base).sum()),
                harms_vs_raw=int((~ok & base).sum()), plant=int((pred==7).sum()),
                delta_pp=float(delta.mean()*100), paired_stratified_bootstrap95_pp=np.quantile(sample*2.5,[.025,.975]).tolist(),
                median_point_displacement_over_native_size=float(np.median([float(r['displacement_over_native_size']) for r in members])),
                pca_applied=sum(int(r['pose_accepted']) for r in members))
    return result


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('panel', type=Path, nargs='?', default=HERE/'pointda_panel.csv')
    with parser.parse_args().panel.open() as stream:
        print(json.dumps(summarize(list(csv.DictReader(stream))),indent=2))

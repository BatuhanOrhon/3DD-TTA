"""Post-hoc audit of zero-start Rotation losses on the two disjoint training panels."""
from pathlib import Path
from zipfile import ZipFile
import io
import json
import sys

import numpy as np

from knowledge.evidence.scan_development_20261219 import pilot as v


def audit(root):
    if v.PANEL not in ('pilot','repeat'):
        raise ValueError('Expected pilot or repeat')
    folder = Path(__file__).parent
    receipt = json.loads((folder/('repeat' if v.PANEL=='repeat' else '')/'receipt.json').read_bytes())
    archive = root/receipt['local']
    if v.g.report.file_sha(archive)!=receipt['sha256']:
        raise ValueError('Archive mismatch')
    with ZipFile(archive) as z:
        cfg,panel = v.read_panel(z.read)
        if cfg['states']!=receipt['state_sha256'] or cfg['package']!=receipt['package']:
            raise ValueError('State or source mismatch')
        blocks = []
        for _,kind,_,name in v.schedule((0,)):
            if kind=='rotation':
                with np.load(io.BytesIO(v.g.checked(z.read,name)),allow_pickle=False) as b:
                    blocks.append(dict(b))
    accepted = np.concatenate([b['accepted'][:,2] for b in blocks])
    labels = np.concatenate([b['labels'] for b in blocks])
    logits = np.concatenate([b['logits'] for b in blocks],2)
    np.testing.assert_array_equal(np.concatenate([b['ids'] for b in blocks]),v.IDS)
    rows = []
    for h,scores in zip(v.HEADS,logits,strict=True):
        pred = v.decision(scores,0)
        def correct(arm):
            return pred[arm]==labels
        source = correct('source')
        zero = correct('zero')
        lost = source & ~zero
        late = np.stack([pred['zero_'+t] for t in ('20','10','0')])
        off = correct('zero_off')
        np.testing.assert_array_equal(pred['zero'][~accepted],pred['zero_off'][~accepted])
        row = dict(panel=v.PANEL,head=h,n=len(labels),source=source.sum(),zero=zero.sum(),
                   losses=lost.sum(),fixes=(~source & zero).sum(),accepted=accepted.sum(),
                   lost_with_pose=(lost & accepted).sum(),lost_without_pose=(lost & ~off).sum(),
                   pose_fixes=(zero & ~off).sum(),pose_losses=(~zero & off).sum(),
                   all_late_wrong=(lost & (late!=labels).all(0)).sum(),
                   same_wrong=(lost & (late==pred['zero']).all(0)).sum(),
                   t0_hits=correct('zero_0').sum(),t0_right_lost=(lost & correct('zero_0')).sum(),
                   source_pred11=(pred['source']==11).sum(),zero_pred11=(pred['zero']==11).sum(),
                   lost_to11=(lost & (pred['zero']==11)).sum(),
                   lost_10_to11=(lost & (labels==10) & (pred['zero']==11)).sum())
        for t,p in zip(('20','10','0'),late):
            row['lost_wrong_t'+t] = (lost & (p!=labels)).sum()
        for arm in ('cf30','d','half'):
            hits = np.stack([panel['rotation',h,arm,s] for s in v.SEEDS])
            row[arm+'_all_correct_on_lost'] = (lost & hits.all(0)).sum()
        rows.append(row)
    return v.g.csv_bytes(rows).replace(b'\r\n',b'\n')


if __name__=='__main__':
    with Path(sys.argv[2]).open('xb') as f:
        f.write(audit(Path(sys.argv[1])))

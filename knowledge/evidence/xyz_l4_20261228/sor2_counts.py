"""Deterministic removal counts on the original L4 development inputs, no inference."""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from knowledge.evidence.xyz_joint_classify_20261226.report import KINDS, csv_text
from knowledge.evidence.xyz_repair_20261226.stress import FILTERS, masks


def counts():
    evidence = Path(__file__).resolve().parent
    root = Path('result/preparation/xyz_l4_20261228')
    rows = []
    for ds in ('modelnet', 'scan', 'shapenet'):
        if ds == 'shapenet':
            run = '20261228T093714Z_xyz_shape5'
            source = json.loads((evidence / (run + '.json')).read_bytes())['extra'][ds]
            path, expected = root / source['name'], source['sha']
        else:
            run = '20261228T065208Z_xyz_full5'
            path = root.parent / 'xyz_joint_classify_20261226' / 'unpacked' / (ds + '_dev.zip')
            receipt = evidence.parent / 'xyz_joint_20261226' / (ds + '_receipt.json')
            expected = json.loads(receipt.read_bytes())['archive_sha256']
        assert sha256(path.read_bytes()).hexdigest() == expected
        with np.load(path, allow_pickle=False) as data:
            for kind in KINDS:
                clouds = data[kind]
                keep = np.stack([masks(x)[[FILTERS.index('gate8'), FILTERS.index('sor2')]] for x in clouds])
                removed = (~keep).sum(axis=2)
                with np.load(root / run / ds / (kind + '.npz'), allow_pickle=False) as saved:
                    for name in ('ids', 'labels'):
                        np.testing.assert_array_equal(data[name], saved[name])
                    np.testing.assert_array_equal(removed[:, 0], saved['removed'])
                assert all(np.ptp(x[k], axis=0).max() > 0 for x, k in zip(clouds, keep[:, 1]))
                rows.append(dict(dataset=ds, condition=kind, clouds=len(clouds), points=clouds.size // 3,
                                 gate8_changed=np.count_nonzero(removed[:, 0]), gate8_removed=removed[:, 0].sum(),
                                 sor2_changed=np.count_nonzero(removed[:, 1]), sor2_removed=removed[:, 1].sum(),
                                 sor2_min_kept=keep[:, 1].sum(axis=1).min()))
    return rows


if __name__ == '__main__':
    print(csv_text(counts()), end='')

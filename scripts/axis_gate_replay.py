"""Replay a fixed choice between two recorded pose arms without using the input corruption."""
import io
import sys
from pathlib import Path
from zipfile import ZipFile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import publication_protocol as p
from scripts.report_publication_tests import csv_bytes, paired, verify


def prefer_wide(rotation):
    skew = rotation - rotation.swapaxes(-1, -2)
    axis = np.abs(skew[..., [2, 0, 1], [1, 2, 0]])
    return (p.degrees(rotation.astype(float)) > 30.001) & (axis.sum(-1) > np.sqrt(3)*axis.max(-1))


def verified_choices(path):
    spec, data, inputs = verify(path)
    if spec['task'] != 'pose' or any(tuple(spec['limits'][m]) != p.LIMITS[m] for m in ('D','move60')):
        raise ValueError('Expected the registered narrow and wide arms')
    wide = spec['arms'].index('move60')
    with ZipFile(path) as z:
        for (c, seed), scores in data.items():
            selected = []
            for start in range(0, len(spec['ids']), p.BLOCK):
                name = f'{c}_s{seed}_b{start:03d}.npz'
                with np.load(io.BytesIO(z.read(name)), allow_pickle=False) as b:
                    selected.extend(prefer_wide(b['pose'][:, wide]))
            scores['axis'] = np.where(selected, scores['move60'], scores['D'])
    return spec, data, inputs


def replay(path):
    spec, data, _ = verified_choices(path)
    # The reporter always subtracts the reference from its entry named D.
    choices = {key: dict(D=v['axis'], frame=v['frame'], baseline=v['D'], move60=v['move60'])
               for key, v in data.items()}
    for row in paired(choices, spec):
        if row['method'] == 'D' and row['reference'] in ('baseline', 'move60'):
            yield dict(row, method='axis', reference='D' if row['reference']=='baseline' else 'move60')


if __name__ == '__main__':
    print(csv_bytes(list(replay(Path(sys.argv[1])))).decode().replace('\r\n', '\n'), end='')

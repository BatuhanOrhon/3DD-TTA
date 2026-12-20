"""Apply the previous matched study to a disjoint panel without stochastic arms."""
from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

from knowledge.evidence.scan_mean_20261220 import paths, run, study

HERE = Path(__file__).parent


def preserve(source, lion, terminal):
    return np.where(source == lion, source, terminal)


@contextmanager
def protocol():
    # Scope every change so the archived study keeps its original configuration.
    original_config, original_decisions = study.config, study.e.decisions

    def config(*args):
        cfg = original_config(*args)
        cfg.update(posterior='mu_z then mu_h conditioned on mu_z, no draws',
                   rng='interpolation key = kind index * 2309 + row',
                   preserve='aligned if aligned == mean else xyz_0')
        return cfg

    def decisions(logits, experiment):
        pred = original_decisions(logits, experiment)
        pred['preserve'] = preserve(pred['aligned'], pred['mean'], pred['xyz_0'])
        return pred

    views = paths.VIEWS[:paths.VIEWS.index('A0')]
    with patch.object(study.e.run, 'GPU', 'NVIDIA L4'), \
            patch.multiple(paths, SEEDS=(), VIEWS=views, ARMS=('xyz', 'mean', 'no_pose'),
                        POSES=('xyz', 'C', 'mean')), \
            patch.multiple(study, HERE=HERE, DIR=HERE.name, config=config), \
            patch.object(study.e, 'decisions', decisions):
        yield study


if __name__ == '__main__':
    dest, package, machine, limit = sys.argv[1:]
    with protocol():
        run.main(Path(dest), package, machine, int(limit))

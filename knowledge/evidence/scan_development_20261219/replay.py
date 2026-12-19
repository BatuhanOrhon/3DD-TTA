"""Check the seven archived Scan panels against the published CSVs without a GPU."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from . import compare, retention_audit, source_control


def check(name, data):
    if data != (compare.ROOT / name).read_bytes():
        raise ValueError(f'Replay differs from {name}')
    print('MATCH', name, flush=True)


def replay(root):
    if compare.v.PANEL != 'pilot':
        raise ValueError('Unset SCAN_DEV_PANEL before replay')
    folders = ('', 'repeat', 'deformation', 'interaction', 'deformation_more', 'completion', 'orientation')
    missing = []
    for folder in folders:
        r = json.loads((compare.ROOT / folder / 'receipt.json').read_bytes())
        if not (root / r['local']).is_file():
            missing.append(f"{r['local']} <- {r['drive']}")
    if missing:
        raise FileNotFoundError('Missing archives under ' + str(root) + '\n' + '\n'.join(missing))

    # The readers check archive hashes, identities and sealed blocks before recounting.
    for cohort in ('matched', 'clean', 'deformation', 'orientation', 'clean_stages'):
        name = 'clean_stages.csv' if cohort == 'clean_stages' else f'{cohort}_effects.csv'
        check(name, compare.report(root, cohort))
    for panel in ('matched', 'repeat'):
        check(f'source_control_{panel}.csv', source_control.report(root, panel))

    # The pilot reader selects its panel at import time. Isolate each selection.
    with TemporaryDirectory() as tmp:
        for panel in ('pilot', 'repeat'):
            dest = Path(tmp) / f'rotation_losses_{panel}.csv'
            subprocess.run([sys.executable, '-m', __package__ + '.rotation_losses', str(root), str(dest)],
                           env=dict(os.environ, SCAN_DEV_PANEL=panel), check=True)
            check(dest.name, dest.read_bytes())
    retention_audit.audit(root)
    print('SCAN_REPLAY_VERIFIED')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('.'), help='Worktree containing result/')
    replay(parser.parse_args().root.resolve())

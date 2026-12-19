"""Recount the A100 panel and its paired controls from local archives without a GPU."""
import argparse
import json
from pathlib import Path
from zipfile import ZipFile

from . import diagnostics, panel as p, report, verify_matched

HERE = Path(__file__).parent


def archive(root, receipt):
    path = root / receipt['local']
    if not path.is_file():
        raise FileNotFoundError(f"{path} <- {receipt['drive']}")
    if path.stat().st_size != receipt['bytes'] or p.g.report.file_sha(path) != receipt['sha256']:
        raise ValueError(f'Archive mismatch for {path}')
    return ZipFile(path)


def match(file, data):
    if file.read_bytes() != data.replace(b'\r\n', b'\n'):
        raise ValueError(f'Recount differs from {file}')
    print('MATCH', file.relative_to(HERE))


def replay(root, previous):
    p.require_repeat()
    old = p.reference_data(previous / p.REF['local'])
    smoke, parent, audit = [json.loads((HERE / phase / 'receipt.json').read_bytes())
                            for phase in ('smoke', 'panel', 'check')]
    if parent['sha256'] != audit['parent'] or parent['reference'] != p.REF['sha256']:
        raise ValueError('Unexpected parent or reference')
    with archive(root, parent) as main, archive(root, smoke) as first, archive(root, audit) as check:
        for name in report.SMOKE:
            for prefix in ('', 'ref_'):
                if p.g.checked(first.read, prefix+name) != p.g.checked(main.read, prefix+name):
                    raise ValueError('Different smoke block')
        for name, data in report.reports(main.read).items():
            if data != p.g.checked(main.read, name):
                raise ValueError(f'Archive differs from recount for {name}')
            match(HERE / 'panel' / name, data)
        for table in (report.effects(main.read), diagnostics.independent_checks(main.read, old)):
            for name, data in table.items():
                match(HERE / 'panel' / name, data)
        cfg = json.loads(p.g.checked(check.read, 'config.json'))
        full = json.loads(p.g.checked(main.read, 'complete.json'))
        selection = verify_matched.selection(full['blocks'])
        if (cfg['parent_config'] != full['config'] or cfg['selected'] != selection
                or cfg['run_id'] != audit['run_id'] or cfg['parent'] != parent['run_id']):
            raise ValueError('Different audit selection')
        # Sealed JSON sorts keys. The archived CSV writer used the original schedule.
        cfg['selected'] = selection
        with ZipFile(previous / p.REF['local']) as legacy:
            match(HERE / 'panel' / 'score_stability.csv', diagnostics.stability(main.read, legacy.read))
            match(HERE / 'check' / 'stages.csv',
                  diagnostics.stage_drift(main.read, legacy.read, check.read, cfg['selected']))
        for name, data in verify_matched.check(check.read, main.read, cfg).items():
            if p.g.checked(check.read, name) != data:
                raise ValueError(f'Different control result for {name}')
        match(HERE / 'check' / 'agreement.json', data=p.g.checked(check.read, 'agreement.json'))
    print('SCAN_PCA_REPLAY_VERIFIED')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('.'), help='Worktree containing A100 archives')
    parser.add_argument('--previous', type=Path, help='Worktree containing the L4 repeat archive')
    args = parser.parse_args()
    replay(args.root, args.previous or args.root)

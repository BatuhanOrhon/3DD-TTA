"""Training-only t50 geometry pilot. No class decisions or reference geometry in the sampler."""
import argparse
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
from types import SimpleNamespace
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
import torch

import cloudfixer_diffusion as diffusion
from cloudfixer_rotation import OutputPose, SURFACE_ARM, pca_basis
from knowledge.evidence.cf9_components_20261223.geometry import gradient
from knowledge.evidence.scan_pca_20261219.report import correction_target
from knowledge.evidence.scan_steps_20261219 import probe as source
from paired_probe import HostSampler
from scripts.run_publication_tests import propose
from knowledge.evidence.cloudfixer_rotation_refocus_20261122.frame_check import normal_patches, select
from scripts.publication_protocol import degrees

HERE = Path(__file__).parent
CONDITIONS = ('original', 'rotation', 'gaussian')
SCIENCE = '3917b4f012b9cfc636b89bfd7db459e4a9b5e6265c0f92297c9bafda3a10a56e'


def load_prior(science: Path, weights: Path, root: Path, device: str) -> tuple:
    assert source.g.report.file_sha(science) == SCIENCE
    assert source.g.report.file_sha(weights) == source.g.scan.ASSETS['input_sha256']
    with ZipFile(science) as archive:
        for name in archive.namelist():
            if name.startswith('official/') and name.endswith('.py'):
                assert '..' not in Path(name).parts
                archive.extract(name, root)
    model, reader, _ = source.read_assets(root / 'official', weights, 'cpu')
    return HostSampler(model.to(device), device), reader


def inputs(folder: Path, dataset: str) -> tuple:
    receipt = json.loads((HERE / f'{dataset}_receipt.json').read_bytes())
    manifest = HERE / f'{dataset}_split.json'
    assert source.g.report.file_sha(manifest) == receipt['split_sha256']
    data = json.loads(manifest.read_bytes())
    archive = folder / receipt['archive']
    assert source.g.report.file_sha(archive) == receipt['archive_sha256']
    with np.load(archive, allow_pickle=False) as d:
        ids, y = d['ids'], d['labels']
        assert ids.tolist() == data['development'] and not set(ids).intersection(data['reserved'])
        rng = np.random.default_rng(20261227)
        n = 1 if dataset == 'modelnet' else 3
        take = np.sort(np.concatenate([rng.choice(np.flatnonzero(y == c), n, replace=False)
                                       for c in np.unique(y)]))
        raw = {k: d[k][take] for k in CONDITIONS}
    return ids[take], y[take], raw, data


class ReachedProposal(Exception):
    """Stop the unmodified sampler before carrying t50 geometry to later steps."""


def prefix(model: HostSampler, x: torch.Tensor, mask: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
    def stop(t, pre, ref):
        if t == 50:
            raise ReachedProposal(pre)
    try:
        source.sample(model, x, mask, noise, output_rotation=stop, **source.POLICIES['proximal_pm'])
    except ReachedProposal as event:
        return event.args[0]
    raise RuntimeError('Missing t50 proposal')


def decision(x, mask, index, q, arm) -> tuple:
    pose = OutputPose(x, mask, index, arm)
    pose.update(50, q, x)
    event = pose.updates[0]
    return np.array(event['pose']), event['reason']


def wide_choices(x, mask, indices, q) -> tuple:
    trial, reason = propose('gate60', q, x, mask, indices)
    if trial is None:
        return np.eye(3), reason, np.eye(3), reason
    rotation = trial.double().numpy()
    assert degrees(rotation) <= 30.001
    normals, weights = normal_patches(x[0].numpy())
    keep = select(normals, weights, np.stack((np.eye(3), rotation)))
    if keep:
        return rotation, reason, rotation, reason
    return rotation, reason, np.eye(3), 'clipped_veto'


def object_rows(model, reader, dataset, ids, labels, raw, info, j, wide):
    target = None
    for kind in CONDITIONS:
        key = int(ids[j]) + info['source_size'] * info['conditions'].index(kind)
        ds = SimpleNamespace(pc_list=raw[kind], label_list=labels, corruption=kind, rotate=True,
                             jitter=False, random_rotation=False, subsample=2048)
        np.random.seed(key)
        points, label, valid, idx = reader(ds, j)
        assert label == labels[j] and np.all(valid) and np.array_equal(idx, np.arange(1024))
        x = torch.as_tensor(points, dtype=torch.float32)[None]
        mask = torch.as_tensor(valid).reshape(1, -1).bool()
        indices = torch.as_tensor(idx).reshape(1, -1)
        if kind == 'original':
            target = x
        for start in (('zero',) if wide else ('gaussian', 'zero')):
            noise = (torch.randn(x.shape, generator=torch.Generator().manual_seed(key))
                     if start == 'gaussian' else torch.zeros_like(x))
            q = prefix(model, x, mask, noise)
            free, first = decision(x, mask, indices, q, 'pose_pca_t50')
            gated, final = decision(x, mask, indices, q, SURFACE_ARM)
            assert final != 'accepted' or (first == 'accepted' and np.array_equal(free, gated))
            if wide:
                proposal, why, applied, checked = wide_choices(x, mask, indices, q)
            # A paired reference is consulted only after both choices have been made.
            true = correction_target(x.numpy(), target.numpy())[0] if kind == 'rotation' else np.eye(3)
            basis, gap = pca_basis(q[0].double().numpy())
            row = dict(dataset=dataset, object_id=ids[j], condition=kind, start=start, key=key,
                       gap=gap, proposal_deg=degrees(basis), unverified=first, verified=final,
                       off_error=degrees(true), unverified_error=degrees(free.T @ true),
                       verified_error=degrees(gated.T @ true))
            if wide:
                row.update(wide=why, rechecked=checked, wide_error=degrees(proposal.T @ true),
                           rechecked_error=degrees(applied.T @ true))
            yield row


@torch.no_grad()
def run(args: argparse.Namespace) -> None:
    if not __debug__:
        raise RuntimeError('Enable validation assertions')
    torch.set_num_threads(3)
    with TemporaryDirectory() as tmp:
        model, reader = load_prior(args.science, args.weights, Path(tmp), args.device)
        print(torch.__version__, args.device, source.POLICIES['proximal_pm'], flush=True)
        start = monotonic()
        # Every arm has the exact same fixed-coefficient SCD update.
        with patch.object(diffusion, 'proximal_chamfer', gradient), args.output.open('x') as f:
            writer = None
            for dataset in ('modelnet', 'scan'):
                panel = inputs(args.data, dataset)
                for j in range(len(panel[0])):
                    for row in object_rows(model, reader, dataset, *panel, j, args.wide):
                        if writer is None:
                            writer = csv.DictWriter(f, fieldnames=list(row), lineterminator='\n')
                            writer.writeheader()
                        writer.writerow(row)
                    f.flush()
                    print(dataset, j+1, round(monotonic()-start, 2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('science', 'weights', 'data', 'output'):
        parser.add_argument(name, type=Path)
    parser.add_argument('--device', choices=('cpu', 'mps'), default='mps')
    parser.add_argument('--wide', action='store_true')
    run(parser.parse_args())

import csv
import io
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import pytest

from scripts import report_scan_t50 as report


def npz(**arrays):
    stream = io.BytesIO()
    np.savez_compressed(stream, **arrays)
    return stream.getvalue()


def test_softmax_mean_uses_float64_and_actual_terminal():
    x = np.full((1, 3, 15), -100, dtype=np.float32)
    # Hard voting chooses class 1, but the probability mean picks class 0.
    x[0, :, :2] = [[5, 0], [1, 3], [1000, 1000.2]]
    pm, t0 = report.probabilities_and_terminal(x)
    assert (pm.tolist(), t0.tolist()) == ([0], [1])
    # Averaging logits instead of probabilities would select class 1.
    x[0, :, :2] = [[2, 0], [2, 0], [0, 100]]
    assert report.probabilities_and_terminal(x)[0].tolist() == [0]
    # Float32 exponentials round away a 1e-8 logit difference, changing the class.
    x.fill(-100)
    x[:, :, 0] = 0
    x[:, :, 1] = np.float32(1e-8)
    assert report.probabilities_and_terminal(x)[0].tolist() == [1]


@pytest.fixture
def small_panel(tmp_path, monkeypatch):
    # Exercise both runtime branches, an ordinary block and exactly five final IDs.
    for name, value in [('N', 37), ('HEADS', ('point2vec', 'dgcnn')), ('CORRUPTIONS', ('lidar',)),
                        ('WORKER_DOCS', tuple(k for k in report.WORKER_DOCS if
                                              not k.startswith('profile_') or k == 'profile_lidar.json'))]:
        monkeypatch.setattr(report, name, value)
    labels = np.arange(report.N) % 15
    label_path = tmp_path / 'label.npy'
    np.save(label_path, labels)
    monkeypatch.setattr(report, 'LABEL_SHA', report.sha(label_path.read_bytes()))
    prior = np.tile(labels.astype(np.uint8), (2, 1, 1))
    prior[:, :, 2:8] = (prior[:, :, 2:8] + 1) % 15
    cf = tmp_path / report.CF_PRED
    cf.write_bytes(prior.tobytes())
    monkeypatch.setattr(report, 'CF_PRED_SHA', report.sha(cf.read_bytes()))
    metadata, store = tmp_path / 'metadata', tmp_path / 'store'
    (metadata / 'source').mkdir(parents=True)
    (metadata / 'source' / 'worker.py').write_text('sample')
    for name in report.DOCUMENTS:
        (metadata / name).write_text(json.dumps({'run_id': report.RUN}) if name == 'config.json' else 'sample')
    store.mkdir()

    def seal(name, raw):
        if isinstance(raw, dict):
            raw = report.json_bytes(raw)
        (store / name).write_bytes(raw)
        digest = report.sha(raw)
        (store / (name + '.sha256')).write_text(digest + '\n')
        return digest

    data = {'data_lidar_5.npy': {'shape': [37, 2, 3]}}
    checks = {'model': 'frozen'}
    monkeypatch.setattr(report, 'DATASET_FILES_SHA', report.map_sha(data))
    monkeypatch.setattr(report, 'CHECKPOINTS_SHA', report.map_sha(checks))
    cfg = seal('config.json', dict(dataset='scanobjectnn_c', split='main_split', seed=0, severity=5,
               objects=37, heads=report.HEADS, corruptions=report.CORRUPTIONS, block_size=32,
               method='pose_pca_surface_t50', steps=8, start=80, tau=.1, retained=.95, denoiser_calls=9,
               probe_indices=[20, 10, 0], dataset_files=data, checkpoint_sha256=checks,
               input_manifest_sha256='718b2bfae66d1e8176f85a610b56c47f67b052bc2b71085a269c9f461b661e97'))
    geo_rt, heads_rt = [seal(f'runtime_{stage}.json', dict(gpu='NVIDIA A100', phase=stage, config_sha256=cfg))
                        for stage in ('geometry', 'heads')]
    smoke = seal('smoke_lidar.npz', npz(ids=np.arange(4)))
    p = seal('profile_lidar.json', dict(condition='lidar', config_sha256=cfg, runtime_sha256=geo_rt,
             smoke_sha256=smoke, batch_size=1, independent_b1_ids=[0, 1],
             trials=[dict(size=1, equivalent=True, headroom=True)]))
    seal('profile.complete.json', dict(config_sha256=cfg, runtime_sha256=geo_rt, profiles={'lidar': p}))
    for name, rt in [('geometry', geo_rt), ('heads', heads_rt)]:
        seal(name + '.complete.json', dict(config_sha256=cfg, runtime_sha256=rt))
    head_smoke = seal('head_smoke.complete.json', dict(config_sha256=cfg, runtime_sha256=heads_rt,
                      geometry_runtime_sha256=geo_rt, calibrations={'lidar': dict(
                          profile_sha256=p, smoke_sha256=smoke, heads={'dgcnn': dict(exact_b1_replay=True)})}))
    for ids in report.blocks(32):
        n = len(ids)
        cls = labels[ids]
        x = np.full((n, 3, 15), -4, np.float32)
        x[np.arange(n), 0, cls] = 10
        x[np.arange(n), 1, cls] = 10
        x[np.arange(n), 2, (cls+1) % 15] = 10
        base = dict(ids=ids, labels=cls, condition='lidar', config_sha256=cfg, profile_sha256=p,
                    runtime_sha256=geo_rt, probe_indices=[20, 10, 0], logits=x, model_ms=np.ones(n),
                    peak_mib=np.full(n, 32))
        g = seal(report.geometry_key('lidar', ids), npz(**base, head='geometry',
                 clouds=np.zeros((n, 3, 2, 3), np.float32), geometry_ms=np.ones(n)))
        for h in report.HEADS:
            b = dict(base, head=h, geometry_sha256=g)
            if h == 'dgcnn':
                b.update(runtime_sha256=heads_rt, head_smoke_sha256=head_smoke)
            seal(f'{h}_lidar_{ids[0]:04d}.npz', npz(**b))
    return dict(store=store, labels=label_path, archive=tmp_path / 'run.zip', metadata=metadata,
                cf_predictions=cf)


def test_complete_archive_and_fresh_zip_recount(small_panel, tmp_path):
    args = small_panel
    report.pack(**args)
    raw = args['archive']
    report.verify(raw, report.file_sha(raw))
    with ZipFile(raw) as z:
        summaries = list(csv.DictReader(io.StringIO(z.read('summary.csv').decode())))
        assert len(summaries) == 4
        for pm, terminal in zip(summaries[::2], summaries[1::2]):
            assert (pm['total_correct'], terminal['total_correct']) == ('37', '0')
            assert (pm['corrected_vs_cf'], terminal['broken_vs_cf']) == ('6', '31')
            assert pm['total_runtime_seconds'] == str(.074)
        assert 'store/geometry_lidar_0032.npz.sha256' in z.namelist()
        assert 'store/geometry_lidar_0032.npz' not in z.namelist()
        corrupt = tmp_path / 'corrupt.zip'
        with ZipFile(corrupt, 'w', compression=ZIP_DEFLATED) as dest:
            manifest = json.loads(z.read('manifest.json'))
            for name in manifest:
                data = z.read(name)
                if name == 'summary.csv':
                    data = data.replace(b'37,37', b'37,36')
                    manifest[name] = report.sha(data)
                dest.writestr(name, data)
            dest.writestr('manifest.json', report.json_bytes(manifest))
    with pytest.raises(ValueError, match='recount disagrees'):
        report.verify(corrupt)
    with pytest.raises(ValueError, match='already exists'):
        report.pack(**args)


@pytest.mark.parametrize('damage', ('hash', 'ids', 'labels', 'nan', 'shape', 'profile', 'probes', 'missing'))
def test_refuses_incomplete_or_corrupt_final_batch(small_panel, damage):
    path = small_panel['store'] / 'dgcnn_lidar_0032.npz'
    with np.load(path) as archive:
        b = dict(archive)
    if damage == 'missing':
        path.unlink()
    elif damage == 'hash':
        path.write_bytes(b'bad')
    else:
        if damage in ('ids', 'labels'):
            b[damage] = b[damage][::-1]
        elif damage == 'nan':
            b['logits'][0, 0, 0] = np.nan
        elif damage == 'shape':
            b['logits'] = b['logits'][:, :2]
        elif damage == 'profile':
            b['profile_sha256'] = 'other'
        else:
            b['probe_indices'] = [0, 10, 20]
        path.write_bytes(npz(**b))
        Path(str(path) + '.sha256').write_text(report.sha(path.read_bytes()))
    with pytest.raises((FileNotFoundError, ValueError)):
        report.pack(**small_panel)
    assert not small_panel['archive'].exists()

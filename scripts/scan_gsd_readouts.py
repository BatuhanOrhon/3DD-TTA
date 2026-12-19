"""Frozen GSDTTA classifiers on archived Scan inputs and repairs, without TTA updates."""
from __future__ import annotations

import io
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cloudfixer_store import sha
from scripts import run_scan_native_frame as historical
from scripts import report_scan_t50 as report
from scripts import run_scan_t50 as store
from scripts import submit_scan as scan
from scripts.publication_protocol import probabilities
from scripts.report_publication_tests import checked, csv_bytes

HEADS = ('dgcnn', 'curvenet', 'pointnext')
CONDITIONS = ('original', *report.CORRUPTIONS)
T50_SHA = '1450012b5c76bf9d9739670fe89d519c9cbbc0deb00b7155af34452abfd0e25b'
N, B = report.N, report.BLOCK
DRAWS = 20261219


def schedule():
    for condition in CONDITIONS:
        for ids in report.blocks(B):
            yield condition, ids, f'{condition}_{ids[0]:04d}.npz'


def fields(head: str, condition: str) -> list[str]:
    views = ['source']
    if head == 'dgcnn':
        views += ['raw_fps', 'unit_fps']
    if condition != 'original':
        views += ['cf30', 't20', 't10', 't0']
    return views


def classifiers(head: str) -> tuple:
    return ('author', 'local') if head != 'pointnext' else ('author',)


def load_model(head: str, which: str, directory: Path):
    if head == 'dgcnn':
        from dgcnn.pytorch.model import DGCNN
        model = DGCNN(SimpleNamespace(k=20, emb_dims=1024, dropout=.5, leaky_relu=1), output_channels=15)
    elif head == 'curvenet':
        from CurveNet.core.models.curvenet_cls import CurveNet
        model = CurveNet(num_classes=15)
    elif head == 'pointnext' and which == 'author':
        from openpoints.utils import EasyConfig
        from openpoints.models import build_model_from_cfg
        cfg = EasyConfig()
        cfg.load(str(directory / 'scanobjectnn_pointnext.yaml'), recursive=False)
        model = build_model_from_cfg(cfg.model)
    else:
        raise ValueError('Unsupported classifier or weight family')
    tag = head if which == 'author' else 'local_' + head
    raw = (directory / (tag + '.npz')).read_bytes()
    if sha(raw) != json.loads((directory / 'weights.json').read_bytes())[head][tag]:
        raise ValueError('Changed weights: ' + tag)
    with np.load(io.BytesIO(raw), allow_pickle=False) as z:
        model.load_state_dict({k: torch.from_numpy(v) for k, v in z.items()}, strict=True)
    return model.cuda().eval().requires_grad_(False)


def validate(row: dict) -> None:
    head, cond = str(row['head']), str(row['condition'])
    n = len(row['ids'])
    x = np.asarray(row['logits'])
    if (head not in HEADS or cond not in CONDITIONS or x.shape != (len(classifiers(head)), len(fields(head, cond)), n, 15)
            or x.dtype != np.float32 or not np.isfinite(x).all()):
        raise ValueError('Invalid logits')
    if not (np.isfinite(row['seconds']) and row['seconds'] > 0 and row['peak_mib'] > 0):
        raise ValueError('Invalid measurement')
    if (np.shape(row['labels']) != (n,) or row['labels'].dtype.kind not in 'iu'
            or not np.isin(row['labels'], np.arange(15)).all()):
        raise ValueError('Invalid labels')


def repairs(old, new, assets: Path, cond: str, ids, y, count: int):
    t50, _ = historical.load_candidates(new, assets, cond, ids, y, count)
    parts = []
    for start in range(0, len(ids), 4):
        group = ids[start:start + 4]
        block = historical.published_cloud(old, cond, int(group[0]))
        report.check_ids(block, group, y, cond)
        parts.append(block['repaired'])
    cf = np.concatenate(parts)
    if cf.shape != (len(ids), count, 3) or not np.isfinite(cf).all():
        raise ValueError('Invalid CF30')
    return [cf, *t50.transpose(1, 0, 2, 3)]


@torch.no_grad()
def measure(head: str, models: list, source: np.ndarray, repaired: list) -> dict:
    from pointnet2_ops import pointnet2_utils as pt
    from pc_utils import scale_to_unit_sphere_torch, scale_to_unit_cube_torch

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    raw = torch.from_numpy(source)
    unit = scale_to_unit_sphere_torch(raw).cuda()
    views = [unit]
    if head == 'dgcnn':
        for x in (raw.cuda(), unit):
            idx = pt.furthest_point_sample(x.contiguous(), 1024)
            views.append(pt.gather_operation(x.transpose(1, 2).contiguous(), idx).transpose(1, 2))
    views.extend(torch.from_numpy(x).cuda() for x in repaired)

    def classify(model, x):
        if head == 'curvenet':
            x = scale_to_unit_cube_torch(x)
        if head == 'pointnext':
            return model(x.contiguous())
        return model(x.transpose(1, 2).contiguous())

    logits = torch.stack([torch.stack([classify(m, v) for v in views]) for m in models])
    torch.cuda.synchronize()
    return dict(logits=logits.cpu().numpy(), seconds=time.monotonic()-start,
                peak_mib=torch.cuda.max_memory_allocated() / 2**20)


def run(head: str, assets: Path, out: Path, package: str, deadline: float) -> None:
    from scripts.diagnose_decoded_spectral import apply_backend_policy
    drive = Path('/content/drive')
    if (not drive.is_mount() or out.resolve().parent != drive / 'MyDrive/thesis/result/scan_gsd_source_20261219'
            or head not in HEADS or not out.name.endswith('_' + head)):
        raise ValueError('Unexpected head or Drive destination')
    backend = apply_backend_policy('controlled')
    torch.manual_seed(1)
    np.random.seed(1)
    gpu = torch.cuda.get_device_name()
    if 'A100' not in gpu or torch.cuda.device_count() != 1:
        raise ValueError('Expected one A100')
    boot = Path('/proc/sys/kernel/random/boot_id').read_text().strip()
    for name, digest in [('cf.zip', report.CF_ARCHIVE_SHA), ('t50.zip', T50_SHA)]:
        if report.file_sha(assets / name) != digest:
            raise ValueError('Wrong archive ' + name)
    for name, obj in scan.ASSETS['files'].items():
        if name.startswith('data/') and report.file_sha(Path(name)) != obj['sha256']:
            raise ValueError('Unexpected Scan input ' + name)
    y = np.load('data/scanobjectnn_c/label.npy', allow_pickle=False).reshape(-1)
    models = [load_model(head, tag, assets / 'model') for tag in classifiers(head)]
    states = [scan.source.state_hash(m) for m in models]
    memory = torch.cuda.mem_get_info()
    config = dict(run_id=out.name, head=head, batch=B, scope='frozen source and score-only replay',
                  seed=1, geometry_seed=0, data=scan.ASSETS['input_sha256'], classifiers=classifiers(head),
                  t50=T50_SHA, cf=report.CF_ARCHIVE_SHA, states=states, package=package, bootstrap_seed=DRAWS)
    out.mkdir(parents=True, exist_ok=True)
    key = store.seal_json(out, 'config.json', config)
    store.seal_json(out, f'env_{time.time_ns()}.json', dict(boot=boot, gpu=gpu, memory=memory, torch=str(torch.__version__),
                    cuda=torch.version.cuda, python=sys.version, command=sys.argv, backend=backend))
    print('MEMORY', head, memory, flush=True)
    done = {}
    with ZipFile(assets/'cf.zip') as old, ZipFile(assets/'t50.zip') as new:
        for cond, ids, suffix in schedule():
            if time.time() >= deadline or not drive.is_mount():
                raise RuntimeError('Time limit or Drive loss')
            points = store.scan.load_points(Path('data/scanobjectnn_c'), cond)[ids]
            meta = dict(config=key, condition=cond, head=head, ids=ids, labels=y[ids], raw_sha=sha(points.tobytes()))
            if ids[0] == 0 and cond in ('original', 'upsampling'):
                warm = measure(head, models, points, [])
                print('WARM', cond, len(ids), warm['seconds'], warm['peak_mib'], flush=True)

            def compute():
                extra = [] if cond == 'original' else repairs(old, new, assets, cond, ids, y, points.shape[1])
                return measure(head, models, points, extra)

            row, h = store.publish_block(out, suffix, meta, compute, validate, producer_boot=boot)
            if sha(store.contents(out, suffix)) != h:
                raise ValueError('Bad readback ' + suffix)
            done[suffix] = h
            print('SEALED', time.strftime('%FT%TZ', time.gmtime()), len(done), suffix,
                  row['seconds'], row['peak_mib'], flush=True)
    if states != [scan.source.state_hash(m) for m in models]:
        raise ValueError('Frozen classifier changed')
    store.seal_json(out, 'complete.json', dict(config=key, blocks=done))


def recount(read) -> dict:
    config = checked(read, 'config.json')
    cfg = json.loads(config)
    head = cfg['head']
    if (head not in HEADS or cfg['batch'] != B or cfg['classifiers'] != list(classifiers(head))
            or cfg['data'] != scan.ASSETS['input_sha256'] or cfg['geometry_seed'] != 0 or cfg['seed'] != 1
            or cfg['cf'] != report.CF_ARCHIVE_SHA or cfg['t50'] != T50_SHA or cfg['bootstrap_seed'] != DRAWS):
        raise ValueError('Unexpected model or archive')
    blocks, groups, labels = {}, {}, {}
    for cond, ids, name in schedule():
        b = checked(read, name)
        blocks[name] = sha(b)
        with np.load(io.BytesIO(b), allow_pickle=False) as saved:
            row = dict(saved)
        validate(row)
        if (row['config'] != sha(config) or row['condition'] != cond or row['head'] != head
                or not np.array_equal(row['ids'], ids)
                or any(labels.setdefault(i, y) != y for i, y in zip(ids, row['labels']))):
            raise ValueError('Block identity changed ' + name)
        groups.setdefault(cond, []).append(row['logits'])
    if json.loads(checked(read, 'complete.json')) != dict(config=sha(config), blocks=blocks):
        raise ValueError('Wrong block inventory')
    y = np.array([labels[i] for i in range(N)])
    ok = {}
    for cond in CONDITIONS:
        scores = np.concatenate(groups[cond], axis=2)
        ok[cond] = {}
        for tag, logits in zip(classifiers(head), scores):
            for field, values in zip(fields(head, cond), logits):
                ok[cond][tag + '_' + field] = values.argmax(-1) == y
            if cond != 'original':
                ok[cond][tag + '_pm'] = probabilities(logits[-3:]).mean(0).argmax(-1) == y
    # Rows in the same bootstrap sample share object IDs across corruptions.
    rng = np.random.default_rng(DRAWS)
    draws = rng.multinomial(N, np.full(N, 1/N), size=10000).astype(float) / N
    results = []
    for group in [*CONDITIONS, 'all15']:
        kinds = CONDITIONS[1:] if group == 'all15' else [group]
        panel = {k: np.stack([ok[c][k] for c in kinds]) for k in ok[kinds[0]]}
        for arm, a in panel.items():
            tag, field = arm.split('_', 1)
            refs = [tag + '_source']
            if field == 'pm':
                refs += [tag + '_cf30', tag + '_t0']
            if tag == 'author' and head != 'pointnext' and field in ('source', 'cf30', 'pm'):
                refs.append('local_' + field)
            for ref in refs:
                delta = a.astype(float) - panel[ref]
                effects = 100 * delta.mean(0)
                lo, hi = np.quantile(draws @ effects, [.025, .975])
                results.append(dict(run_id=cfg['run_id'], head=head, group=group, arm=arm, reference=ref,
                                    n=a.size, correct=a.sum(), accuracy=a.mean(), reference_correct=panel[ref].sum(),
                                    fixes=(delta>0).sum(), losses=(delta<0).sum(), pp=effects.mean(), lo=lo, hi=hi))
    return {'summary.csv': csv_bytes([r for r in results if r['group'] in ('original', 'all15')]),
            'per_corruption.csv': csv_bytes(results)}


if __name__ == '__main__':
    model_name, directory, destination, digest, end = sys.argv[1:]
    target = Path(destination)
    run(model_name, Path(directory), target, digest, float(end))
    for filename, data in recount(lambda k: (target / k).read_bytes()).items():
        store.sealed(target / filename, data)
    print('READOUT_VERIFIED', target.name, flush=True)

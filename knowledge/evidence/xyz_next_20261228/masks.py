"""All 4,352 development clouds, without inference or label-dependent decisions."""
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np
from scipy.spatial import cKDTree

from knowledge.evidence.xyz_joint_classify_20261226 import inference as x
from knowledge.evidence.xyz_repair_20261226.stress import FILTERS, masks

from .audit import BASE, CHECK, KINDS, OLD, PREP, RUNS, STRIDE, csv_text, digest, panel, save, sha
from .filters import selections, validate_reader

OFFICIAL = BASE/'unpacked/official'


def readers() -> tuple:
    from scripts import shapenet_inference as shape
    assert sha(OFFICIAL/'datasets/dataloader.py') == '2db915713b2b5592070da2bd6a750a171af48a13c395f55ddbfaa76469626162'
    assert sha(OFFICIAL/'utils/pc_utils.py') == 'a13d74e5579abe93e4809771c35d2f8f6b20c4cefa7568ccafc1bade07c51399'
    with ZipFile(PREP/RUNS['cross']/'source.zip') as source:
        assert source.read('scripts/shapenet_inference.py') == Path(shape.__file__).read_bytes()
    ops = x.author_definitions(OFFICIAL/'utils/pc_utils.py',
                               ('rotate_pc','rotate_shape','scale','farthest_point_sample_np'), dict(np=np))
    return x.source.official_item(OFFICIAL), shape.prepare, SimpleNamespace(**ops)


def blind_indices(raw: np.ndarray) -> np.ndarray:
    # Use the reader's float32 predicate on nearby pairs in the same row-major order.
    index = np.arange(len(raw))
    pairs = cKDTree(raw).query_pairs(.000101, output_type='ndarray')
    a, b = pairs[np.lexsort((pairs[:, 1], pairs[:, 0]))].T
    close = np.power(raw[a]-raw[b], 2).sum(1) < 1e-8
    a, b = a[close], b[close]
    first = ~np.isin(a, b)
    index[b[first]] = a[first]
    return index


def inspect_reader(ds: str, kind: str, key: int, raw: np.ndarray, tools: tuple) -> tuple:
    reader, prepare, ops = tools
    if ds == 'shapenet':
        np.random.seed(key)
        points, mask, idx = prepare(raw, kind, ops)
    else:
        points, mask, idx = (a[0].numpy() for a in x.read_input(raw, 0, kind, key, reader, 'cpu'))
    validate_reader(points, mask, idx)
    assert len(raw) == len(points) and len(raw) >= 20
    np.testing.assert_array_equal(points, ops.rotate_pc(ops.scale(raw, 'unit_std')).astype(points.dtype))
    blind = blind_indices(raw)
    if kind in ('density_inc','occlusion','lidar'):
        np.testing.assert_array_equal(idx, blind)
    else:
        np.testing.assert_array_equal(idx, np.arange(len(raw)))
    # SHREC FPS can mask unique rows too. Compare duplicate membership before that cap.
    assert mask.sum() == min(2048, (idx == np.arange(len(idx))).sum())
    return mask.sum(), np.count_nonzero(idx != blind), digest(mask.tobytes() + idx.astype('<i8').tobytes())


def audit_masks() -> None:
    assert __debug__
    tools = readers()
    counts, summaries = [], []
    for ds, stride in STRIDE.items():
        with panel(ds) as data:
            ids = data['ids']
            for j, kind in enumerate(KINDS):
                clouds = data[kind]
                gate, sor, valid, blind, reader = [], [], [], [], []
                indices = sha256()
                for uid, raw in zip(ids, clouds, strict=True):
                    legacy = masks(raw)
                    for name, keep, _ in selections(raw):
                        expected = legacy[FILTERS.index(name)]
                        np.testing.assert_array_equal(keep, expected)
                        np.testing.assert_array_equal(np.flatnonzero(keep), np.flatnonzero(expected))
                        if name == 'gate8':
                            gate.append(keep)
                        elif name == 'sor2':
                            sor.append(keep)
                            indices.update(np.flatnonzero(keep).astype('<i4').tobytes())
                            n, changed, h = inspect_reader(ds, kind, int(uid+j*stride), raw[keep], tools)
                            valid.append(n)
                            blind.append(changed)
                            reader.append(h)
                gate, sor = np.stack(gate), np.stack(sor)
                if ds in CHECK:
                    assert digest(gate.tobytes()) == CHECK[ds]['masks'][kind]
                counts.append(dict(dataset=ds, condition=kind, clouds=len(clouds), points=clouds.size//3,
                                   gate8_changed=(~gate.all(1)).sum(), gate8_removed=(~gate).sum(),
                                   sor2_changed=(~sor.all(1)).sum(), sor2_removed=(~sor).sum(),
                                   sor2_min_kept=sor.sum(1).min()))
                summaries.append(dict(dataset=ds, condition=kind, rows=len(ids), min_valid=min(valid),
                                      max_valid=max(valid), under_1024=(sor.sum(1)<1024).sum(),
                                      blind_changed=np.count_nonzero(blind), blind_rows=sum(blind),
                                      sor2_sha256=digest(sor.tobytes()), original_index_sha256=indices.hexdigest(),
                                      reader_sha256=digest(''.join(reader).encode())))
                print(ds, kind, len(ids), min(valid), sum(blind), flush=True)
    assert len(counts) == 48 and sum(r['rows'] for r in summaries) == 4352
    assert csv_text(counts).encode() == (OLD/'sor2_counts.csv').read_bytes()
    save('mask_parity.csv', csv_text(summaries))


if __name__ == '__main__':
    audit_masks()

import numpy as np
import pytest
import torch

from knowledge.evidence.scan_pca_20261219 import panel as p
from knowledge.evidence.scan_pca_20261219.report import correction_target


def test_reference_keys_include_skipped_background_and_last_block():
    jobs = list(p.schedule())
    assert len(jobs) == len({j[3] for j in jobs}) == 72
    assert [len(p.IDS[t]) for _, _, t, _ in jobs[:4]] == [32,32,32,24]
    assert [len(p.views(s)) for s in (0,1,2)] == [41,21,21]
    for seed, kind, take, name in jobs:
        for j in range(take.start, take.stop):
            assert p.key(seed, kind, j) == (seed*11 + p.META['conditions'].index(kind))*2309 + p.IDS[j]
    assert len(set(p.META['reserve']) & set(p.IDS)) == 0


def test_pca_input_and_unrotated_scd_stay_separate(monkeypatch):
    x = torch.randn(1,32,3)
    valid = torch.ones((1,32), dtype=torch.bool)
    ind = torch.arange(32)[None]
    matrix = torch.tensor([[.8660254,-.5,0],[.5,.8660254,0],[0,0,1.]])
    proposed, sampled = [], []

    def sample(prior, x, mask, noise, observe, output_rotation, **kw):
        sampled.append(True)
        if observe:
            observe(80,x*.5,x+1,x+2,.5,0.)
            observe(50,x,x+3,x+4,1.,0.)
        if output_rotation:
            assert output_rotation(80,x,x) is None
            assert torch.equal(output_rotation(50,x,x),matrix)
        return (x[:,None].repeat(1,3,1,1)+len(sampled)), dict(candidate_indices=[20,10,0])

    def update(self, t, q, ref):
        assert t == 50 and ref is x and self.observed is x
        proposed.append(q)
        if len(proposed) in (2,3):
            self.pose = matrix
            self.updates.append(dict(reason='accepted'))
            return matrix
        self.updates.append(dict(reason='unstable'))

    monkeypatch.setattr(p.v.p, 'sample', sample)
    monkeypatch.setattr(p.v.p.OutputPose, 'update', update)
    frames, row = p.trajectory(None,x,valid,ind,x)
    assert len(proposed) == 4 and len(sampled) == 2
    for i,q in enumerate(proposed):
        torch.testing.assert_close(q, x+i)
    np.testing.assert_array_equal(row['clouds'][5],(x+4)[0])
    assert frames.shape == (20,32,3)
    np.testing.assert_array_equal(row['reason'], [1,0,0,1])
    torch.testing.assert_close(frames[5:8],frames[-3:])
    torch.testing.assert_close(frames[8:11],frames[11:14])
    assert not torch.equal(frames[5:8],frames[8:11])


def test_correction_in_the_prior_frame_and_misaligned_rows():
    matrix = np.array([[0.,-1,0],[1,0,0],[0,0,1]])
    x = np.random.default_rng(42).normal(size=(4,32,3))
    correction = correction_target(x @ matrix * 2 + 1, x)
    np.testing.assert_allclose(correction, np.tile(matrix.T,(4,1,1)), atol=1e-10)
    np.testing.assert_allclose(p.degrees(correction), 90.)
    with pytest.raises(ValueError, match='rigid'):
        correction_target(x, x[::-1])


def test_comparisons_do_not_mix_pm_and_terminal_or_repeat_zero():
    for seed in (0,1):
        n = len(p.starts(seed))
        names = p.views(seed)
        scores = np.zeros((3,len(names),24,15),np.float32)
        for start in p.starts(seed):
            for arm in ('d','off'):
                scores[:,names.index(start+'_'+arm+'_20'),:,2] = 4.
                scores[:,names.index(start+'_'+arm+'_10'),:,2] = 4.
                scores[:,names.index(start+'_'+arm+'_0'),:,3] = 4.
        row = dict(logits=scores,reason=np.ones((24,n,4),int),seed=seed)
        pred, flags = p.controls(row)
        assert pred.shape == (3,1+2*n,24) and flags.shape == (24,n)
        assert np.all(pred[:,1:] == 2)
        assert np.all(p.predictions(scores[0], seed)['random_d_0'] == 3)
        which = [0]+[names.index(s+'_'+a+'_'+str(t)) for s in p.starts(seed)
                     for a in ('d','off') for t in p.LATE]
        ref = dict(logits=scores[:,which], accepted=flags, seed=seed)
        np.testing.assert_array_equal(p.controls(ref, True)[0],pred)


def test_full_and_tail_smoke_verify_rejections_and_raw_identity():
    for n,seed in ((32,0),(24,1)):
        s = len(p.starts(seed))
        row = dict(ids=p.IDS[-n:], labels=np.zeros(n), seed=seed, condition='rotation', raw_sha='ok',
                   logits=np.zeros((3,len(p.views(seed)),n,15),np.float32),
                   clouds=np.zeros((n,s,6,1024,3),np.float32), metrics=np.zeros((n,s,6,4)),
                   rotation=np.tile(np.eye(3), (n,s,4,1,1)), reason=np.ones((n,s,4)),
                   seconds=1.,peak_mib=1.)
        p.validate(row)
        pred, accepted = p.controls(row)
        ref = dict(row, pred=pred, accepted=accepted)
        assert all(len(a)==0 for a in p.compare_reference(row,ref))
        with pytest.raises(ValueError, match='Unpaired'):
            p.compare_reference(row, dict(ref, raw_sha='changed'))
        row['logits'][0,p.views(seed).index('random_d_20'),0,3] = 5
        assert p.compare_reference(row,ref)[0].tolist() == [[0,1,0]]
        with pytest.raises(ValueError, match='Rejected'):
            p.validate(row)


def test_offline_recount_checks_72_digests_and_groups(tmp_path, monkeypatch):
    import csv
    from knowledge.evidence.scan_pca_20261219 import run, report
    monkeypatch.setattr(p.v, 'PANEL', 'repeat')
    monkeypatch.setattr(p.v, 'META', p.META)
    store = p.g.store
    cfg = store.seal_json(tmp_path,'config.json',run.config('mock','hash','vm'))
    store.seal_json(tmp_path,'smoke.json',dict(config=cfg))
    labels = np.repeat(np.arange(15),8)
    blocks,old = {},{}
    points = np.random.default_rng(10).normal(size=(120,8,3)).astype(np.float32)
    for seed,kind,take,name in p.schedule():
        n, s = len(p.IDS[take]),len(p.starts(seed))
        xyz = np.zeros((n,s,6,2048 if kind=='upsampling' else 1024,3),np.float32)
        xyz[:,:,:2,:8] = points[take,None,None]
        meta = dict(p.identity(seed,kind,take,points,labels),producer_boot='vm',config=cfg,seconds=1.,peak_mib=1.)
        def write(count, **kw):
            return store.scan.npz(**meta, logits=np.zeros((3,count,n,15),np.float32),**kw)
        if name in run.SMOKE:
            store.sealed(tmp_path/('ref_'+name),write(1+6*s,accepted=np.zeros((n,s),bool)))
        data = write(len(p.views(seed)),clouds=xyz,metrics=np.zeros((n,s,6,4)),
                     rotation=np.tile(np.eye(3),(n,s,4,1,1)),reason=np.ones((n,s,4),int))
        store.sealed(tmp_path/name,data)
        store.sealed(tmp_path/('prior_'+name),write(len(p.v.views(seed))))
        blocks[name] = dict(digest=p.g.sha(data),seconds=1.,peak_mib=1.,
                            changed_predictions=[],changed_acceptance=[])
        old[name] = dict(meta, pred=np.zeros((3,1+2*s,n),int), accepted=np.zeros((n,s),bool))
    store.seal_json(tmp_path,'complete.json',dict(config=cfg,blocks=blocks))
    read = lambda k:(tmp_path/k).read_bytes()
    rows = list(csv.DictReader(report.reports(read)['summary.csv'].decode().splitlines()))
    assert len(rows)==3*(51+26+26)
    assert all(r['total_examples']=='600' and r['total_correct']=='40' for r in rows)
    d = report.effects(read)
    assert len(d['contrasts.csv'].splitlines()) == 91
    assert len(d['rotation_transitions.csv'].splitlines()) == 1441
    from knowledge.evidence.scan_pca_20261219.diagnostics import independent_checks, stability, stage_drift
    audit = stability(read, lambda k:read('prior_'+k))
    result = list(csv.DictReader(audit.decode().splitlines()))
    assert [int(r['n']) for r in result if r['head']=='all'] == [6480,17280]
    assert all(float(r['max_tv'])==0 for r in result)
    from io import BytesIO
    for k in run.SMOKE:
        with np.load(BytesIO(read('prior_'+k)),allow_pickle=False) as block:
            store.sealed(tmp_path/('full_ref_'+k),store.scan.npz(ids=block['ids'],pilot_logits=block['logits']))
    stages = stage_drift(read,lambda k:read('prior_'+k),lambda k:read('full_'+k),run.SMOKE)
    paired = list(csv.DictReader(stages.decode().splitlines()))
    assert len(paired)==12 and int(paired[-1]['n'])==3*56
    assert all(int(r['different_classes'])==0 for r in paired)
    checks = independent_checks(read,old)
    assert set(checks) == {'source_deltas.csv','interaction.csv','device_accuracy.csv'}
    devices = list(csv.DictReader(checks['device_accuracy.csv'].decode().splitlines()))
    assert sum(int(r['n']) for r in devices)==23760
    assert all(r['l4']==r['a100'] and int(r['changed'])==0 for r in devices)
    assert len(checks['source_deltas.csv'].splitlines()) == 109
    assert all(float(r['effect'])==0 for r in csv.DictReader(checks['interaction.csv'].decode().splitlines()))
    (tmp_path/name).write_bytes(b'corrupt')
    with pytest.raises(ValueError,match='SHA'):
        report.read_panel(read)


def test_disagreement_selects_whole_blocks_and_checks_old_order():
    from knowledge.evidence.scan_pca_20261219 import verify_matched as verify
    blocks = {j[3]:dict(digest='fixture',changed_predictions=[],changed_acceptance=[]) for j in p.schedule()}
    blocks['rotation_0_00.npz']['changed_predictions'] = [[0,1,1]]
    blocks['original_1_96.npz']['changed_acceptance'] = [[1,0]]
    assert list(verify.selection(blocks)) == ['rotation_0_00.npz','original_1_96.npz']
    meta = dict(seed=0,condition='rotation',ids=p.IDS[:32],labels=np.zeros(32),keys=np.zeros(32),
                raw_sha='a',producer_boot='vm',seconds=1.,peak_mib=1.)
    new = dict(meta, logits=np.zeros((3,41,32,15),np.float32),
               metrics=np.zeros((32,2,6,4)),clouds=np.zeros((32,2,6,1024,3)),
               rotation=np.tile(np.eye(3),(32,2,4,1,1)),reason=np.ones((32,2,4),int))
    old = dict(meta, logits=np.zeros((3,13,32,15),np.float32),accepted=np.zeros((32,2),bool))
    assert verify.compare(old,new) == ([],[])
    old['logits'][1,7,5,3] = 10.
    old['accepted'][5,1] = True
    assert verify.compare(old,new) == ([[1,3,5]],[[5,1]])
    with pytest.raises(ValueError,match='producer_boot'):
        verify.compare(dict(old,producer_boot='wrong'),new)


def test_pca_archive_checks_bytes_before_opening(tmp_path):
    from zipfile import ZipFile
    from knowledge.evidence.scan_pca_20261219.replay import archive
    path = tmp_path/'proof.zip'
    with ZipFile(path, 'x') as z:
        z.writestr('result', 'ok')
    meta = dict(local=path.name, bytes=path.stat().st_size, sha256=p.g.report.file_sha(path))
    with archive(tmp_path, meta) as z:
        assert z.read('result') == b'ok'
    with pytest.raises(ValueError, match='Archive mismatch'):
        archive(tmp_path, dict(meta, sha256='wrong'))


def test_original_pilot_reader_rejects_wrong_archive_and_preserves_views(tmp_path):
    from knowledge.evidence.scan_pca_20261219 import verify_matched as vm
    fake = tmp_path/'other.zip'
    fake.write_bytes(b'wrong')
    with pytest.raises(ValueError, match='Unexpected repeat archive'):
        vm.original_pilot(fake)
    for seed in (0, 1, 2):
        wanted = [0, 5, 6, 7, 8, 9, 10] + ([] if seed else [14, 15, 16, 17, 18, 19])
        assert vm.common_views(p.v, seed) == wanted

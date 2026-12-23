"""Match historical counts by data set, classifier, and corruption. Never pool clean rows."""
import csv
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
from knowledge.evidence.paired_final_20261220.protocol import SETS, KINDS, csv_bytes

HEADS = ('dgcnn','curvenet','pointnext','pointmae','point2vec')
ARMS = ('CF30','D','XYZ_PM','conditional')
HISTORICAL = ('XYZ_N8_s0','XYZ_N8_s2','D_s2','CF30_s2','LION_PM_s0','LION_t50_PM_s0')


def read(path):
    with path.open() as f:
        yield from csv.DictReader(f)


def counts():
    scores, refs = {}, {}
    def add(ds, h, k, method, correct, n, reference):
        if k not in KINDS[1:]:
            return
        assert int(n) == SETS[ds][0] and 0 <= int(correct) <= int(n)
        row = scores.setdefault((ds,h,k), {})
        assert method not in row
        row[method] = int(correct)
        if method == 'CF30':
            refs[ds,h] = reference

    for ds in SETS:
        path = HERE.parent/'paired_final_20261220'/(ds+'_per_corruption.csv')
        for r in read(path):
            if r['method'] in ARMS:
                assert r['seed']=='0'
                add(ds,r['head'],r['group'],r['method'],r['correct'],r['n'],'paired_final_20261220/B1')
    for r in read(HERE.parent/'gsd_scan_20261219/pointnext/per_corruption.csv'):
        if r['arm']=='author_pm' and r['reference']=='author_cf30':
            for m, field in [('D','correct'),('CF30','reference_correct')]:
                add('scan','pointnext',r['group'],m,r[field],r['n'],'gsd_scan_20261219/author')
    for r in read(HERE.parent/'scan_t50_five_20261201/per_corruption.csv'):
        if r['backbone'] in HEADS[3:] and r['method']=='pose_pca_surface_t50_pm':
            assert (r['severity'],r['seed'],r['status']) == ('5','0','complete')
            for m, field in [('D','n_correct'),('CF30','cf_correct')]:
                add('scan',r['backbone'],r['corruption'],m,r[field],r['n_examples'],'scan_t50_five_20261201')
    for r in read(HERE.parent/'cloudfixer_surface_four_20261128/per_corruption.csv'):
        if r['model'] in HEADS[:3]:
            add('modelnet',r['model'],r['group'],'XYZ_N8_s0',r['baseline_pm_correct'],r['n'],'')
        if r['model']=='pointnext':
            for m, field in [('D','pm_correct'),('CF30','cf_correct')]:
                add('modelnet','pointnext',r['group'],m,r[field],r['n'],'cloudfixer_surface_four_20261128')
    seed2={'xyz_n8__late3':'XYZ_N8_s2','baseline__late3':'D_s2','plain_cloudfixer__plain_first_logits':'CF30_s2'}
    for r in read(HERE.parent/'point2vec_candidates_20261130/per_corruption.csv'):
        if r['method'] in seed2:
            assert (r['seed'],r['severity'],r['status'])==('2','5','complete')
            add('modelnet','point2vec',r['corruption'],seed2[r['method']],r['n_correct'],r['n_examples'],'')
    for ds,path,fields in [('modelnet','lion_surface_pm_20261202/comparison.csv',('old','new')),
                           ('scan','lion_scan_surface_pm_20261202/per_corruption.csv',('old_pm','new_pm'))]:
        for r in read(HERE.parent/path):
            for m,field in zip(HISTORICAL[-2:],fields):
                add(ds,'pointmae',r['corruption'],m,r[field],r['n'],'')
    for r in read(HERE.parent/'submit_controls_20261217/full_s0_per_corruption.csv'):
        if r['head'] in HEADS[3:] and r['arm']=='D' and r['reference']=='CF30' and r['group'].endswith('_5'):
            assert (r['batch'],r['seed']) == ('96','0')
            for m, field in [('D','correct'),('CF30','reference_correct')]:
                add('modelnet',r['head'],r['group'][:-2],m,r[field],r['n'],'submit_controls_20261217/B96')
    for ds in SETS:
        for h in HEADS:
            for k in KINDS[1:]:
                assert {'CF30','D'} <= scores[ds,h,k].keys()
        path = HERE/(ds+'_per_corruption.csv')
        if path.exists():
            for r in read(path):
                assert r['head'] in HEADS[2:] and r['method'] in ARMS[2:] and r['seed']=='0'
                add(ds,r['head'],r['group'],r['method'],r['correct'],r['n'],'')
            assert all(set(ARMS) <= scores[ds,h,k].keys() for h in HEADS for k in KINDS[1:])
    assert len(scores) == 150
    return scores,refs


def table():
    scores,refs = counts()
    for ds,(n,_) in SETS.items():
        for h in HEADS:
            for group in ('all15',*KINDS[1:]):
                kinds = KINDS[1:] if group=='all15' else [group]
                total = n*len(kinds)
                rates = {}
                for key in (*ARMS,*HISTORICAL):
                    rows = [scores[ds,h,k] for k in kinds]
                    if key in rows[0]:
                        rates[key] = 100*sum(row[key] for row in rows)/total
                result = dict(dataset=ds,head=h,group=group,n=total,historical=refs[ds,h],
                              paired_cf=h in HEADS[:2])
                for key in (*ARMS,*HISTORICAL):
                    result[key+'_pct'] = round(rates[key],6) if key in rates else ''
                for m in ARMS[2:]:
                    for b in ARMS[:2]:
                        result[m+'_minus_'+b+'_pp'] = round(rates[m]-rates[b],6) if m in rates else ''
                yield result


if __name__=='__main__':
    rows = list(table())
    (HERE/'comparison.csv').write_bytes(csv_bytes(rows))
    for r in rows:
        if r['group']=='all15':
            print(r['dataset'], r['head'], *(r[m+'_pct'] for m in ARMS))

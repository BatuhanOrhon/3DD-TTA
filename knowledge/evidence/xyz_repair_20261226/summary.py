"""Derive a common comparison from verified top-1 counts without pooling different datasets."""
import csv
from .tables import r
from .policy import HERE

TRANSFER=HERE.parent/'xyz_transfer_20261226'
DOMAINS=('modelnet','scan','shapenet','shapenet_mn')
GROUPS=(*r.KINDS,'all15','ex_background')
FIELDS=('aligned','cf9','cf30','grad','grad_filtered','prox','prox_filtered','two_prox','source_filtered','cf_filtered')


def table(file):
    with file.open() as f:
        return list(csv.DictReader(f))


def counts(stem,root=HERE):
    rec={}
    for name in ('per_corruption','summary'):
        for z in table(root/(stem+'_'+name+'.csv')):
            rec[z['group'],z['method']]=int(z['correct'])
    return rec


def aggregate():
    out=[]
    paired=table(HERE/'single_paired.csv')
    for domain in DOMAINS:
        shape=domain.startswith('shapenet')
        data='shapenet' if shape else domain
        mn=domain=='shapenet_mn'
        n=64 if shape else 120
        b=counts(data+'_check')
        main=counts(data,TRANSFER)
        c=counts('shapenet_cross_all') if shape else {}
        effect=table(HERE/(data+'_check_paired.csv'))
        if not shape:
            control=counts(data+'_equal')
            delta=table(HERE/(data+'_equal_paired.csv'))
        for k in GROUPS:
            row=dict(domain=domain,condition=k,n=n*({'all15':15,'ex_background':14}.get(k,1)))
            row.update({name:None for name in FIELDS})
            def pick(group,a,ref):
                v,=[v for v in group if (v['group'],v['method'],v['reference'])==(k,a,ref)]
                assert int(v['n'])==row['n']
                return v
            row['aligned']=b[k,'aligned']
            if not mn:
                row.update(grad=b[k,'F'],grad_filtered=b[k,'filtered'],prox=b[k,'prox'])
                if k!='ex_background':row['cf9']=main[k,'CF9']
                else:row['cf9']=main['all15','CF9']-main['background','CF9']
            if shape:
                tag='mn' if mn else 'shape'
                compare=pick(paired,'single_'+tag,'cf_'+tag)
                equal=pick(paired,'single_'+tag,'cf_'+tag+'_filtered')
                row.update(source_filtered=int(pick(paired,'source_filtered','aligned')['correct']),
                           two_prox=c[k,'XYZ_'+tag])
                assert int(compare['baseline'])==c[k,'CF30_'+tag]
            else:
                compare=pick(effect,'prox_filtered','CF30')
                equal=pick(delta,'prox_filtered','cf_filtered')
                row.update(source_filtered=control[k,'source_filtered'],two_prox=b[k,'prox_combined'])
                assert control[k,'grad_filtered']==row['grad_filtered']
            row.update(cf30=int(compare['baseline']),cf_filtered=int(equal['baseline']),
                       prox_filtered=int(equal['correct']))
            assert row['prox_filtered']==int(compare['correct'])
            if not mn:
                assert row['prox_filtered']==b[k,'prox_filtered'] and row['cf30']==b[k,'CF30']
            for key,z in [('standard',compare),('equal',equal)]:
                for col in ('pp','lo','hi','fixes','losses'):row[key+'_'+col]=z[col]
                assert int(z['fixes'])-int(z['losses'])==row['prox_filtered']-int(z['baseline'])
            out.append(row)
        rows={z['condition']:z for z in out if z['domain']==domain}
        for key in FIELDS:
            if rows['all15'][key] is None:continue
            assert rows['all15'][key]==sum(rows[k][key] for k in r.KINDS[1:])
            assert rows['ex_background'][key]==rows['all15'][key]-rows['background'][key]
    return r.csv_text(out)


if __name__=='__main__':print(aggregate(),end='')

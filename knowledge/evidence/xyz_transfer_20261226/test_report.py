import csv
import unittest
import numpy as np
from . import report as r
from .scores import decide


class Checks(unittest.TestCase):
    def test_guard(self):
        s=np.array([[5,1],[3,1],[1,1]],np.float32)
        f=np.array([[0,1],[1,3],[2,5]],np.float32)
        for k in ('pmax','entropy','margin'):
            y=decide(s+10,f,k)
            np.testing.assert_array_equal(y.argmax(1),[0,0,1])
        with self.assertRaises(ValueError):
            decide(s,f[:-1])
        with self.assertRaises(ValueError):
            decide(s,np.full_like(f,np.nan))

    def test_pair(self):
        ids=r.SHAPE_IDS
        self.assertEqual(len(np.unique(ids)),64)
        self.assertTrue(0<min(ids) and max(ids)<10261)
        y=np.zeros(64,int)
        z=np.zeros((64,5,55),np.float32)
        z[:,3,1]=4
        b=dict(ids=ids,labels=y,methods=r.methods('shapenet'),dataset='shapenet',condition='rotation',
               keys=ids+6*10261,moved=np.zeros(64,bool),elapsed=np.ones(64),logits=z,seconds=90.,peak_mib=3.)
        r.validate('shapenet','rotation',b,ids,y)
        with self.assertRaises(AssertionError):
            r.validate('shapenet','rotation',dict(b,keys=ids),ids,y)
        with self.assertRaises(AssertionError):
            r.validate('shapenet','rotation',dict(b,labels=y+1),ids,y)
        b.update(checked=ids==ids[0],noPCA=z[:,-1].copy())
        r.validate('shapenet','rotation',b,ids,y)
        with self.assertRaises(AssertionError):
            r.validate('shapenet','rotation',dict(b,noPCA=b['noPCA']+1),ids,y)
        rows=r.tables('shapenet','check',{k:b for k in r.KINDS})
        pair=next(v for v in csv.DictReader(rows['paired.csv'].splitlines())
                  if (v['method'],v['reference'],v['group'])==('F','CF30','all15'))
        self.assertEqual((int(pair['fixes']),int(pair['losses'])),(960,0))
        self.assertAlmostEqual(float(pair['pp']),100.)
        v=np.zeros((64,2,3,55),np.float32)
        v[:,:,:2,1]=6
        v[:,:,2,0]=20
        v[0,1]=v[0,0,:,::-1]
        v[1,1,:2]=v[1,0,2]
        b.update(probes=v,plain_move=ids<=ids[1],moved=ids==ids[1],noPCA=v[:,0,-1],checked=ids<=ids[1])
        z[:,-1]=v[:,0,-1]
        r.validate('shapenet','rotation',b,ids,y)
        with self.assertRaises(AssertionError):
            r.validate('shapenet','rotation',dict(b,plain_move=ids==ids[0]),ids,y)
        rows=r.tables('shapenet','pm',{k:b for k in r.KINDS})
        got={v['method']:int(v['correct']) for v in csv.DictReader(rows['summary.csv'].splitlines())
             if v['group']=='clean'}
        self.assertEqual([got[m] for m in ('F','plain','noPCA','F_PM','noPCA_PM')],[64,63,64,1,0])

    def test_submission(self):
        from . import submit
        from tempfile import TemporaryDirectory
        from contextlib import redirect_stdout
        from pathlib import Path
        from io import StringIO
        import json
        with TemporaryDirectory() as tmp:
            d=Path(tmp)
            setup=d/'setup_r2'
            setup.mkdir()
            (setup/'owner.json').write_text(json.dumps(dict(boot='sim',session='tta-xyz-joint-t4-20261226-r2',
                                                           deadline_epoch=1)))
            (setup/'canonical_verified.json').write_text('{"status":"passed"}')
            config=json.loads((submit.BASE/'transfer.json').read_bytes())
            file='xyz_'+submit.sha256(b'unit').hexdigest()[:16]+'.zip'
            (d/file).write_bytes(b'unit')
            (d/(file+'.uploaded')).write_text(submit.sha256(b'unit').hexdigest())
            for name,h in config['parts']:
                (d/(name+'.uploaded')).write_text(h)
            for ds in [['modelnet','scan'],['shapenet']]:
                with redirect_stdout(StringIO()):
                    submit.prepare(d,file,ds)
                p,=d.glob('*_xyz_'+ds[0]+'.py')
                # Execute the phase's own byte reconstruction with the launch function stubbed.
                def inspect_phase(body,scope):
                    scope['launch']=lambda plan,code: self.assertEqual((plan['datasets'],code),(ds,p.read_text()))
                ns={'exec':inspect_phase}
                exec(p.read_text(),ns)
                self.assertEqual(len(ns['_joint_plan']['parts']),0 if ds[0]=='shapenet' else 18)

    def test_timing(self):
        import json
        from hashlib import sha256
        from tempfile import TemporaryDirectory
        from pathlib import Path
        from .timing import timings
        with TemporaryDirectory() as d:
            l,t=Path(d)/'l4',Path(d)/'t4'
            (t/'timing').mkdir(parents=True)
            for ds,step,c in [('modelnet',9840,40),('scan',2309,15)]:
                for root,gpu in ((l,'NVIDIA L4'),(t,'Tesla T4')):
                    (root/ds).mkdir(parents=True)
                    (root/ds/'environment.txt').write_text(json.dumps(dict(gpu=gpu)))
                    (root/ds/'config.json').write_text(json.dumps(dict(batch=1,inputs='sample')))
                    for k in ['rotation','gaussian']:
                        token=ds+' '+k if root==l else 'timing '+ds+'_'+k
                        p=root/(ds if root==l else 'timing')/(token.split()[1]+'.npz')
                        ids=np.arange(120)
                        from knowledge.evidence.xyz_joint_classify_20261226.report import METHODS
                        np.savez(p,ids=ids,condition=k,keys=ids+step*r.KINDS.index(k),dataset=ds,methods=METHODS,
                                 batch=1,labels=ids%c,logits=np.zeros((120,9,c),np.float32),moves=np.zeros((120,9),bool),
                                 seconds=30 if root==l else 45,peak_mib=1.)
                        with (root/'stdout.log').open('a') as f:
                            print('sample BLOCK_READY',token,sha256(p.read_bytes()).hexdigest(),file=f)
            total=list(csv.DictReader(timings(l,t).splitlines()))[-1]
            self.assertEqual(float(total['L4_faster_pct']),50.)
            self.assertAlmostEqual(float(total['L4_time_saved_pct']),100/3)

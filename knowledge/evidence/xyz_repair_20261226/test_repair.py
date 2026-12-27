import unittest
import numpy as np
from .prepare_shape import sample


class Samples(unittest.TestCase):
    def test_sampling(self):
        mesh=b'v 1 0 1\nv 1 1 0\nv 0 1 1\nf -1 -2 -3\n'
        a=sample(mesh,1,32)
        self.assertEqual(a.shape,(32,3))
        np.testing.assert_array_equal(sample(mesh,1,32),a)
        self.assertEqual(len(np.unique(a,axis=0)),32)
        np.testing.assert_allclose(a.mean(0),0,atol=1e-6)
        self.assertAlmostEqual(np.linalg.norm(a,axis=1).max(),1.)
        for bad in (mesh+b'f 1 2 4',b'v 0 0 0\nf 1 1 1',b'v nan 0 0\nf 1 1 1'):
            with self.assertRaises(ValueError):sample(bad,0,32)

    def test_filter(self):
        from .rules import spatial
        rng=np.random.default_rng(7)
        points=rng.uniform(-1,1,(900,3)).astype('float32')
        far=rng.uniform(6,60,(50,3)).astype('float32')
        a=np.vstack((points,far))
        keep,partial,_=spatial(a)
        from .rules import component_keep
        self.assertTrue(component_keep(a)[:900].all() and not component_keep(a)[900:].any())
        self.assertTrue(keep[:900].all() and not keep[900:].any() and not partial)
        idx=rng.permutation(len(a))
        np.testing.assert_array_equal(spatial(a[idx]*2)[0],keep[idx])
        self.assertTrue(spatial(points)[0].all())
        self.assertTrue(spatial(np.vstack((points,points)))[1])
        with self.assertRaises(ValueError):spatial(np.full((11,3),np.nan))

    def test_tables(self):
        from . import tables as t
        import csv
        ids=np.arange(40)
        z=np.zeros((40,len(t.ARMS),40),np.float32)
        z[:,t.ARMS.index('inverse'),1]=10
        for m in ('prox','prox_filtered','prox_random','prox_graph'):
            z[:,t.ARMS.index(m)]=-np.log(40.)
        blocks={}
        for k in t.CORE:
            b=blocks[k]=dict(dataset='modelnet',condition=k,ids=ids,labels=ids*0,methods=t.ARMS,
                keys=ids+9840*t.r.KINDS.index(k),logits=z,partial=ids<2,removed=ids*0,length=ids*0+1024,
                tail=ids*0,sparse=ids*0,dup=ids*0,elapsed=ids*0+1,seconds=40.,peak_mib=2.,
                prox_probes=np.zeros((40,3,40),np.float32))
            t.validate('modelnet',k,b,ids,ids*0)
        results=t.tables('modelnet','unit',blocks)
        got={v['method']:int(v['correct']) for v in csv.DictReader(results['summary.csv'].splitlines())}
        self.assertEqual([got[m] for m in ('F','combined','two_views')],[280,266,0])
        with self.assertRaises(AssertionError):
            t.validate('modelnet',k,dict(b,keys=ids),ids,ids*0)

    def test_replay(self):
        from . import policy as p
        from .rules import choices,ARMS
        rng=np.random.default_rng(11)
        z=rng.normal(size=(9,len(ARMS),40)).astype('float32')
        partial=np.arange(9)<3
        filtered=np.arange(9)>5
        z[~filtered,ARMS.index('filtered')]=z[~filtered,2]
        other=np.where(filtered[:,None],z[:,ARMS.index('filtered')],z[:,ARMS.index('inverse')])
        variants=z[:,[ARMS.index(m) for m in p.EXTRA]]
        a=p.results(z[:,:3],other,filtered,partial,variants)
        b=choices(z,partial)
        for name in (*p.BASE,'filtered','combined','combined_guard'):
            np.testing.assert_array_equal(a[name],b[name])
        active=partial|filtered
        np.testing.assert_array_equal(a['protected'][active],b['combined'][active])
        np.testing.assert_array_equal(a['protected'][~active],b['F_guard'][~active])
        with self.assertRaises(AssertionError):p.results(z[:,:3],other,filtered,filtered,variants)
        blocks={k:dict(base=z[:,:3],extra=other,filtered=filtered,partial=partial,labels=np.arange(9),
                     seconds=3.,peak_mib=3.,reused=filtered,variants=variants) for k in p.r.KINDS}
        self.assertIn('protected',p.tables('modelnet','mock',blocks)['summary.csv'])

    def test_choice(self):
        from .policy import ranking,CAND
        s={k:dict(n=32,clean=dict(filtered=23,combined=24,protected=18,combined_guard=21,F=23),
                   core7=dict(filtered=101,combined=111,protected=151,combined_guard=199,CF30=110))
                   for k in ('a','b','c')}
        for d in s.values():
            for name in CAND:
                d['clean'].setdefault(name,23)
                d['core7'].setdefault(name,90)
        self.assertEqual(ranking(s)['winner'],'combined')
        s['a']['core7']['combined']=100
        self.assertEqual(ranking(s)['winner'],'filtered')

    def test_cross(self):
        from . import cross as c
        import csv
        a,b=map(c.positions,'ab')
        np.testing.assert_array_equal(np.sort(np.r_[a,b]),np.arange(64))
        with self.assertRaises(AssertionError):c.positions('c')
        z=np.zeros((32,5,55),np.float32)
        z[:8,1,1]=1
        z[:12,3,1]=1
        data={k:dict(logits=z,labels=np.zeros(32,int),seconds=1.,peak_mib=2.) for k in c.p.r.KINDS}
        t=c.tables('pilot',data)
        rows=[v for v in csv.DictReader(t['summary.csv'].splitlines()) if v['group']=='all15']
        self.assertEqual([int(v['correct']) for v in rows],[480,360,480,300,480])
        self.assertEqual(float(rows[0]['change_in_gap_pp']),12.5)
        reduced=c.p.GROUPS['ex_background']
        self.assertEqual(len(reduced),14)
        self.assertNotIn(c.p.r.KINDS.index('background'),reduced)
        cloud=np.random.default_rng(4).normal(size=(120,3)).astype('float32')
        raw=np.repeat(cloud,2,axis=0)
        calls=[]
        def one(ds,env,raw,k,key,only_f):
            calls.append(only_f)
            return np.arange(55,dtype='float32')
        for name in c.p.CAND:
            calls.clear()
            _,_,n,extra=c.modelnet_view(one,None,raw,'lidar',5,name)
            self.assertEqual(extra,name.endswith('combined'))
            self.assertEqual(n,0)
            self.assertEqual(calls,['cf']+(['prox'] if name.startswith('prox') else [True])*(1+extra))

    def test_matched_prefilter(self):
        from . import cross as c
        calls=[]
        def one(ds,env,pts,k,key,only_f):
            calls.append((env,only_f))
            return np.full(55,len(pts),dtype=np.float32)
        raw=np.random.default_rng(66).uniform(-1,1,(1024,3))
        base=np.ones((5,55),np.float32)
        same,n=c.control(one,'shape','mn',raw,'original',8,base)
        self.assertEqual(n,0)
        self.assertFalse(calls)
        np.testing.assert_array_equal(same,base)
        raw[:32]*=1000
        changed,n=c.control(one,'shape','mn',raw,'background',8,base)
        self.assertGreaterEqual(n,32)
        self.assertEqual(calls,[('shape','aligned'),('shape','cf'),('mn','cf')])
        np.testing.assert_array_equal(changed[[2,4]],base[[2,4]])
        self.assertTrue((changed[[0,1,3]]==len(raw)-n).all())
        x=[dict(ids=c.p.r.SHAPE_IDS[c.positions(h)],labels=np.arange(32),keys=np.arange(32),
                logits=np.broadcast_to(base,(32,5,55))) for h in 'ab']
        merged=c.merge(x)
        blocks={k:dict(merged,seconds=2.,peak_mib=1.) for k in c.p.r.KINDS}
        self.assertIn('filtered_CF30_mn',c.tables('mock',blocks,c.FILTERED)['paired.csv'])

    def test_stress(self):
        from . import stress as s,stress_eval as e
        x=np.random.default_rng(42).normal(size=(1024,3)).astype('float32')
        cases={}
        for k in e.CASES:
            z,flags=e.inputs(x,124,k)
            if k in s.CAM:
                self.assertEqual(len(z),5)
                np.testing.assert_array_equal(z[1]@s.ROT.T.astype('float32'),x)
                np.testing.assert_array_equal(z[3]@s.ROT.T.astype('float32'),z[2])
            else:
                self.assertTrue(flags[0].all())
                if not flags[1].all():np.testing.assert_array_equal(flags[1],flags[2])
            calls=[]
            def mock(pts):
                calls.append(1)
                return np.array([len(calls),0.],np.float32)
            vals,n=e.evaluate(z,flags,k,mock,np.full((2,2),2.) if k in s.CAM else None)
            self.assertEqual(len(calls),n)
            self.assertEqual(n,3 if k in s.CAM else len(set(map(bytes,flags))))
            cases[k]=dict(logits=vals[None],active=flags[None],labels=np.array([0]),
                          seconds=1.,peak_mib=1.,calls=np.array([n]))
        tables=e.tables('modelnet','mock',cases)
        self.assertIn('camera,unknown,unrelated',tables['paired.csv'])
        self.assertIn('severities,gate8,radius8',tables['paired.csv'])

    def test_equal(self):
        from . import equal as m
        from .policy import results
        rng=np.random.default_rng(876)
        b=dict(base=rng.normal(size=(3,3,15)),extra=rng.normal(size=(3,15)),variants=rng.normal(size=(3,4,15)),
               filtered=np.array([1,0,0],bool),partial=np.array([0,1,0],bool))
        z=m.baseline(b)
        a=results(**dict(z=b['base'],**{k:v for k,v in b.items() if k!='base'}))
        np.testing.assert_array_equal(z[:,2:4],z[:,:2])
        np.testing.assert_array_equal(z[:,4],a['filtered'])
        np.testing.assert_array_equal(z[:,5],a['prox_filtered'])
        data={k:dict(logits=z,labels=np.arange(3),changed=b['filtered'],seconds=1.,peak_mib=2.) for k in m.r.KINDS}
        self.assertIn('all15,grad_filtered,cf_filtered',m.tables('scan','sim',data)['paired.csv'])

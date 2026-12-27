"""Pin train identities before looking inside the private synset ZIPs."""
import ast, csv, json, sys
from collections import Counter
from hashlib import sha256
from pathlib import Path
import numpy as np


def choose(root):
    split=root/'shapenet_split.csv'
    assert sha256(split.read_bytes()).hexdigest()=='f73c15b7c3eaaa38557768709801cbbd5919d305acc8e408e50cc104ed7136ab'
    rows=list(csv.DictReader(split.open()))
    assert len(rows)==len(set(r['modelId'] for r in rows))==len(set(r['id'] for r in rows))==51190
    assert Counter(r['split'] for r in rows)=={'train':35765,'val':5159,'test':10266}
    official=list(csv.DictReader((root/'label_candidates.csv').open()))
    tree=ast.parse(Path('datasets/pointflow_datasets.py').read_text())
    flow=next(ast.literal_eval(node.value) for node in tree.body if isinstance(node,ast.Assign)
              and getattr(node.targets[0],'id','')=='synsetid_to_cate')
    freq=Counter(r['synsetId'] for r in rows if r['split']=='test')
    counts=np.bincount(np.load(root/'data/shapenet_c/label.npy',allow_pickle=False).ravel())
    assert len(official)==len(counts)==len(flow)==55
    selected=[]
    for label in (0,6,14,17,18,27,32,48):
        synset,name=list(flow.items())[label]
        spec=official[label]
        assert (spec['candidate_synset_id'],spec['candidate_pointflow_name'])==(synset,name)
        assert freq[synset]==int(spec['archive_count'])==counts[label]
        assert list(freq.values()).count(freq[synset])==1 and list(counts).count(counts[label])==1
        train=[r for r in rows if r['synsetId']==synset and r['split']=='train']
        rng=np.random.default_rng([20261231,int(synset)])
        chosen=[train[i] for i in rng.choice(len(train),size=12,replace=False)]
        selected.append(dict(label=label,name=name,synset=synset,choices=chosen))
    return selected


if __name__=='__main__':
    print(json.dumps(choose(Path(sys.argv[1])),separators=(',',':')))

"""Train versus held-out duplicate audit. Never alters splits. Run with PYTHONHASHSEED=0."""
import csv, re, html, json
from pathlib import Path
from collections import defaultdict
from hashlib import sha256
import numpy as np
def read(s):
    with open('data/processed/'+s+'.csv',encoding='utf8',newline='') as f:
        yield from csv.DictReader(f)
def grams(s):
    # Exact token windows. Hash only orders the prefix. Compare original tuples.
    t=re.findall(r'\w+',html.unescape(s).casefold())
    return set(zip(t,t[1:],t[2:],t[3:],t[4:])) if len(t)>=5 else {tuple(t)}
def prefix(a):
    # For Jaccard >= .85 at most floor(.15 * |A|) elements of A are absent in B.
    return sorted(a,key=lambda q:(hash(q),q))[:1+15*len(a)//100]
def run():
    products={}; texts=set(); groups={}; index=defaultdict(list); counts={}
    for s in ['val','test']:
        products[s]=set(); counts[s]=0
        for i,row in enumerate(read(s)):
            a=grams(row['text']); groups[s,i]=a
            products[s].add(row['product_id']); counts[s]+=1
            digest=sha256(row['text'].encode()).digest()
            assert digest not in texts
            texts.add(digest)
            for k in prefix(a): index[k].append((s,i))
    products['train']=set(); hits={}; counts['train']=0
    for j,row in enumerate(read('train')):
        products['train'].add(row['product_id']); counts['train']+=1
        digest=sha256(row['text'].encode()).digest()
        assert digest not in texts
        texts.add(digest)
        a=grams(row['text']); n=len(a)
        for key in {ki for k in prefix(a) for ki in index.get(k,())}:
            b=groups[key]; m=len(b)
            if 100*min(m,n)<85*max(m,n):continue
            same=len(a&b); union=m+n-same
            if 100*same>=85*union and same/union>hits.get(key,(0,None))[0]: hits[key]=(same/union,j)
        if j%50000==0:print(j,len(hits),flush=True)
    assert sum(map(len,products.values()))==len(set.union(*products.values()))
    summary={}
    for s in ['val','test']:
        ids=sorted(i for k,i in hits if k==s)
        summary[s]=dict(n=counts[s],near=len(ids),indices=ids)
    Path('analysis/duplicates.json').write_text(json.dumps(summary))
    with open('analysis/near_pairs.csv','w',newline='') as f:
        w=csv.writer(f,lineterminator='\n');w.writerow(['split','row_zero_based','train_row_zero_based','jaccard'])
        for (s,i),(v,j) in sorted(hits.items()):w.writerow([s,i,j,v])
    print(counts,{s:v['near'] for s,v in summary.items()})
if __name__=='__main__':run()

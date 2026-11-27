"""Post-hoc chance-coverage check using same-site empty and vessel counterfactuals."""
import csv

import numpy as np

from collect import HERE, ROOT, RUNS

with np.load(ROOT/'data/reference.npz') as f:
    truth=f['xy_truth']
    spacing=np.c_[f['sx'],f['sy']]
    sites=f['site']
rows=[]
for seed,mode in RUNS:
    with np.load(HERE/f'{seed}_{mode}.npz') as f:
        assert np.array_equal(sites,f['sites'])
        coords=f['coords']
        valid=f['valid']
    offset=(coords[...,None,:]-truth[:,None,None,None,:,:])*spacing[:,None,None,None,None,:]
    d=np.linalg.norm(offset,axis=-1)
    matched=np.minimum(np.maximum(d[...,0,0],d[...,1,1]),np.maximum(d[...,0,1],d[...,1,0])) <= 3.5
    matched &= valid
    for world,name in enumerate(('empty','nodules','vessel')):
        rows.append(dict(seed=seed, mode=mode,world=name,
                         **{f'top{k}':int(matched[:,world,:k].any(axis=-1).sum()) for k in (1,3,5,10)}))
with (HERE/'事后空背景同址覆盖.csv').open('w',newline='',encoding='utf-8-sig') as f:
    w=csv.DictWriter(f,fieldnames=rows[0].keys())
    w.writeheader()
    w.writerows(rows)
for r in rows:
    if r['mode']=='joint':
        print(r)

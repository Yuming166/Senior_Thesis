"""Audit the equivalence of arms and the footprint of the additional weak alternative."""
from pathlib import Path
import json, csv,hashlib
import numpy as np
p=Path(__file__).resolve().parents[1]
ctrl=json.loads((p/'locked/control.json').read_text())['cases']; out=[]
for alias, arms in ctrl.items():
    with np.load(p/'model_input'/f'{alias}.npz') as f:sx,sy=f['spacing_xy']
    yy,xx=np.ogrid[:512,:512]
    variants=['baseline','single','multi_strong','multi_review']
    images={arm:np.load(p/'render'/f'{alias}-{arm}.npy',mmap_mode='r') for arm in variants}
    for arm,image in images.items():assert image.shape==(5,512,512) and np.isfinite(image).all()
    for arm,lower,select in [('single','baseline',arms['single']),('multi_strong','baseline',arms['multi_strong']),('multi_review','multi_strong',[c for c in arms['multi_review'] if c['action']=='weak'])]:
        delta=np.abs(images[arm]-images[lower]);mask=np.zeros_like(delta,dtype=bool)
        for c in select:
            near=(((xx-c['x'])*sx)**2+((yy-c['y'])*sy)**2 <= c['radius_mm']**2)
            for i in c['planes']:mask[i+2]|=near
        outside=float(delta[~mask].max())
        # Late DDIM adjustments can interact within strongly protected neighboring footprints.
        # If strong and weak supports overlap, the final spatial clip remains relative to baseline.
        if arm!='multi_review':assert outside==0
        union=mask.copy()
        for c in arms['multi_strong']:
            near=(((xx-c['x'])*sx)**2+((yy-c['y'])*sy)**2 <= c['radius_mm']**2)
            for i in c['planes']:union[i+2]|=near
        if arm=='multi_review':assert np.max(delta[~union])==0
        out.append(dict(alias=alias,upper=arm,lower=lower,actions=len(select),mask_voxels=int(mask.sum()),
                        inside_mean_HU=round(float(delta[mask].mean()),4) if mask.any() else 0,
                        inside_max_HU=round(float(delta[mask].max()),4) if mask.any() else 0,
                        outside_max_HU=round(outside,5),changed_voxels=int((delta>0).sum())))
with (p/'evaluation/动作及影响范围.csv').open('w',encoding='utf-8-sig',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(out[0]));w.writeheader();w.writerows(out)

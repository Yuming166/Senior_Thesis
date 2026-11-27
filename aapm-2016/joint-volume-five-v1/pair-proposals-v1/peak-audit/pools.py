from pathlib import Path
import csv
import sys
from itertools import zip_longest
import numpy as np
from scipy.ndimage import maximum_filter
HERE=Path(__file__).resolve().parent
BASE=HERE.parents[1]
sys.path.insert(0,str(BASE/'reader'))
from legacy_features import responses, localize


def extrema(response, mask):
    return np.argwhere(mask & (response>1e-6) & (response==maximum_filter(response,3)))


def make_pairs(pts,spacing,signal=None):
    i,j=np.triu_indices(len(pts), k=1)
    physical=np.linalg.norm((pts[i]-pts[j])*spacing,axis=1)
    eligible=(physical>=3.4)&(physical<=16)
    i,j=i[eligible],j[eligible]
    if signal is not None:
        z=signal[tuple(pts.T)]
        priority=np.lexsort((j,i,-np.maximum(z[i],z[j]),-np.minimum(z[i],z[j])))
        i,j=i[priority],j[priority]
    return np.stack((pts[i],pts[j]),axis=1)


def intermixed(first,second,limit):
    seen=set()
    picks=[]
    for inputs in zip_longest(first,second):
        for p in inputs:
            if p is None:continue
            key=tuple(p.ravel())
            if key in seen:continue
            seen.add(key)
            picks.append(p)
            if len(picks)==limit:return np.asarray(picks)
    return np.asarray(picks).reshape(-1,2,2)


def hits(pairs,truth,spacing):
    dist=np.linalg.norm((pairs[:,:,None,:]-truth[None,None,:,:])*spacing,axis=-1)
    return np.minimum(np.maximum(dist[:,0,0],dist[:,1,1]),np.maximum(dist[:,0,1],dist[:,1,0]))<=3.5


def save(name, rows):
    with (HERE/name).open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader();writer.writerows(rows)


def main():
    with np.load(BASE/'data/input.npz') as f:
        site=f['site'];cases=f['case'];spacing=np.c_[f['sx'],f['sy']]
    with np.load(BASE/'data/reference.npz') as f:
        t=f['xy_truth']
        np.testing.assert_array_equal(f['site'],site)
    a,b=np.ogrid[:65,:65]
    rows=[]
    for seed in ('primary','repeat'):
        for arm in ('uncoupled','joint'):
            images=np.load(BASE/'render'/seed/(arm+'.npy'),mmap_mode='r')
            with np.load(BASE/'reader'/f'obs_{seed}_{arm}.npz') as f: original=f['coords'][:,:,0]
            for k,(st,s,xy) in enumerate(zip(site,spacing,t)):
                mask=np.hypot((a-32)*s[0],(b-32)*s[1])<=12
                for h,scene in enumerate(['empty','nodules','vessel']):
                    rr=responses(images[k,h],s)
                    fused=np.average(rr,axis=0,weights=[1,2,4,2,1])
                    fp=extrema(fused,mask)
                    planes=[extrema(r,mask) for r in rr]
                    cp=planes[2]
                    sets=[('fused',fp),('fused_center',np.unique(np.concatenate([fp,cp]),axis=0)),('all',np.unique(np.concatenate([fp]+planes),axis=0))]
                    pairs_f=make_pairs(fp,s,fused)
                    pairs_c=make_pairs(cp,s,rr[2])
                    if len(pairs_f):
                        np.testing.assert_array_equal(pairs_f[0],original[k,h])
                    else:
                        assert np.all(original[k,h]<0)
                    mix=intermixed(pairs_f,pairs_c,10)
                    for pool,points in sets:
                        pairs=pairs_f if pool=='fused' else make_pairs(points,s)
                        found=hits(pairs,xy,s)
                        shortlist = hits(mix,xy,s) if pool=='fused_center' else found if pool=='fused' else None
                        row=dict(seed=seed,arm=arm,case=cases[k],site=st,scene=scene,pool=pool,n_points=len(points),n_pairs=len(pairs),oracle=int(found.any()))
                        for n in (1,3,5,10):
                            row[f'k{n}']=int(shortlist[:n].any()) if shortlist is not None else ''
                        rows.append(row)
            print(seed,arm,flush=True)
    save('候选覆盖逐位置.csv',rows)
    groups={}
    for row in rows:
        key=tuple(row[k] for k in ('seed','arm','scene','pool'))
        groups.setdefault(key,[]).append(row)
    total=[]
    for (seed,arm,scene,pool),rs in groups.items():
        summary=dict(seed=seed,arm=arm,scene=scene,pool=pool,n=len(rs))
        for k in ('n_points','n_pairs'):summary[k]=round(sum(r[k] for r in rs)/len(rs),2)
        for k in ('oracle','k1','k3','k5','k10'):summary[k]=sum(r[k] for r in rs) if rs[0][k]!='' else ''
        total.append(summary)
    save('候选覆盖汇总.csv',total)

if __name__=='__main__':main()

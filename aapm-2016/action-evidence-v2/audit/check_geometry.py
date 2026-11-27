"""Independent checks on stored blind proposals and on possible changes achievable by the frozen generator."""
from pathlib import Path
import csv
import json
import numpy as np

OUT = Path(__file__).resolve().parent
BASE = OUT.parent

def save(name, rows):
    with (OUT / name).open('w', encoding='utf-8-sig', newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

def acceptable(pred, truth, spacing):
    d=np.linalg.norm((pred[..., :, None, :] - truth[..., None, :, :])*spacing,axis=-1)
    return np.minimum(np.maximum(d[...,0,0],d[...,1,1]),np.maximum(d[...,0,1],d[...,1,0]))<=3.5

def read():
    scene=np.load(BASE/'data/scenes.npz',allow_pickle=False)
    r=np.load(BASE/'render/outcomes.npz',allow_pickle=False)
    n=len(scene['site'])
    for k in ('case','site','conditions'):
        assert np.array_equal(scene[k],r[k]),k
    assert list(scene['conditions'])==['empty','nodules','vessel']
    assert len(np.unique(scene['case']))==10 and len(np.unique(scene['site']))==n
    vols=scene['vols']
    assert np.array_equal(vols[:,1,1],vols[:,2,1])
    assert np.all(np.any(vols[:,1,[0,2]]!=vols[:,2,[0,2]],axis=(1,2,3)))
    assert np.array_equal(r['proposal'][:,1],r['proposal'][:,2])
    assert np.array_equal(r['valid'][:,1],r['valid'][:,2])
    score=r['score']
    valid=np.concatenate([np.ones((n,3,1),dtype=bool),r['valid'].astype(bool)],axis=2)
    assert score.shape==valid.shape==(n,3,4) and np.all(np.isfinite(score[valid]))
    sp=np.column_stack([scene['sx'],scene['sy']])[:,None,None,None,None,:]
    gt=scene['xy_truth'][:,None,None,:,:]
    geom=acceptable(r['xy'],gt,sp)&valid&(score>-99)
    prop=acceptable(r['proposal'],gt,sp)&r['valid']
    return scene,r,vols,geom,prop

def main():
    s,r,vols,geom,prop=read()
    case=s['case']
    n=len(case)
    assert geom.shape==(n,3,4)
    rows=[]
    for pat in [*np.unique(case),'全部']:
        m=np.ones(n,dtype=bool) if pat=='全部' else case==pat
        g=geom[m,1]
        initial=g[:,0]
        possible=g[:,1:].any(axis=1)
        reachable=(~initial)&possible
        spoiled=initial & ((~g[:,1:])&r['valid'][m,1]).any(axis=1)
        rows.append({'病例':pat,'场景数':int(m.sum()),'标准生成几何命中':int(initial.sum()),
                     '任一动作可几何命中_事后上界':int((initial|possible).sum()),
                     '可新增位置数':int(reachable.sum()),'可能被某个局部动作破坏的位置':int(spoiled.sum()),
                     '3对中至少一对覆盖真坐标':int(prop[m,1].any(axis=1).sum()),
                     '可新增且3对都没覆盖真坐标':int((reachable & ~prop[m,1].any(axis=1)).sum())})
    save('候选与动作空间上限.csv',rows)
    fixed=[]
    for a in range(4):
        v=r['valid'][:,:,max(a-1,0)] if a else np.ones((n,3),dtype=bool)
        selected=np.where(v,a,0)
        chosen=np.take_along_axis(geom,selected[:,:,None],axis=2)[:,:,0]
        base=geom[:,:,0]; g0=base[:,1];g1=chosen[:,1]
        fixed.append({'指定动作':a,'双灶纠正':int((~g0&g1).sum()),'双灶移错':int((g0&~g1).sum()),'双灶几何命中':int(g1.sum()),
                      '血管两支在几何上被定位_未设阈值':int(chosen[:,2].sum())})
    save('固定动作独立复算.csv',fixed)
    print(rows[-1]); print(fixed)
if __name__=='__main__':main()

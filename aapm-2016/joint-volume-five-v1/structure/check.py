"""Independent verification of published tabular outcomes on the saved volumes."""
from collections import deque
from itertools import product
from pathlib import Path
import csv
import numpy as np

HERE = Path(__file__).resolve().parent
deltas = list(product((-1,0,1),repeat=3))


def read_rows(name):
    with (HERE/name).open(encoding='utf-8-sig') as file:
        return list(csv.DictReader(file))


def flooded(binary, disks):
    centre = len(binary)//2
    s0, s1 = [set((centre,int(x),int(y)) for x,y in np.argwhere(binary[centre]&disk)) for disk in disks]
    if not s0 or not s1:
        return 'missing'
    visited = set(s0)
    todo = deque(s0)
    Z,X,Y = binary.shape
    while todo:
        go = todo.popleft()
        if go in s1:
            return 'connected'
        for dz,dx,dy in deltas:
            key=go[0]+dz,go[1]+dx,go[2]+dy
            if key in visited:
                continue
            z,x,y=key
            if 0<=z<Z and 0<=x<X and 0<=y<Y and binary[z,x,y]:
                visited.add(key)
                todo.append(key)
    return 'separate'


def main():
    with np.load(HERE.parent/'data/reference.npz') as r:
        signal=r['signal'][:,:,1:6]
        routine=r['reference']
        sites=r['site']
        spacing=np.stack([r['sx'],r['sy']],axis=-1)
        xy=r['xy_truth']
    coords=np.stack(np.mgrid[:65,:65],axis=-1)
    n_tests=0
    for seed in ['primary','repeat']:
        rows=read_rows('连通逐位置_'+seed+'.csv')
        gt={r['site']:r for r in rows if r['window']=='five' and r['level']=='0.5' and r['arm']=='joint'}
        group=sorted(set(list(range(0,240,17))+
            [next(i for i,site in enumerate(sites) if gt[site]['eligible']=='1' and site.startswith(c)) for c in sorted(set(s[:4] for s in sites)) if any(gt[s]['eligible']=='1' and s.startswith(c) for s in sites)]))
        for arm in ['uncoupled','joint']:
            scene=np.load(HERE.parent/f'render/{seed}/{arm}.npy',mmap_mode='r')
            codes={r['site']:r for r in rows if r['arm']==arm and r['window']=='five' and r['level']=='0.5'}
            bysite={r['site']:r for r in read_rows('形态逐位置_'+seed+'.csv') if r['arm']==arm}
            for i,site in enumerate(sites):
                mask=np.linalg.norm((coords-32)*spacing[i],axis=-1)<=12
                src=np.take((scene[i,2].astype('float64')-scene[i,1])[:,mask],[0,1,3,4],axis=0).ravel()
                truth=np.take((signal[i,2]-signal[i,1])[:,mask],[0,1,3,4],axis=0).ravel().astype('float64')
                ratio=float(src@truth)/float(truth@truth)
                assert abs(ratio-float(bysite[site]['transfer_all'])) < 1e-8
                err=np.mean([np.mean(abs(s[mask].astype('float64')-r[mask])) for s,r in zip(scene[i,1],routine[i,1])])
                assert abs(err-float(bysite[site]['reference_mae_nodules'])) < 1e-8
                if i not in group:
                    continue
                disks=[np.sum(((coords-p)*spacing[i])**2,axis=-1)<=1.5**2 for p in xy[i]]
                peak=min((-signal[i,1,2])[d].max() for d in disks)
                for j,col in [(1,'out_nodule'),(2,'out_vessel')]:
                    active=(scene[i,0]-scene[i,j])>=.5*peak
                    state=flooded(active&mask,disks)
                    assert state==codes[site][col]
                    n_tests += 1
    return n_tests


if __name__=='__main__':
    print('逐位置传递系数与双灶HU误差复算960次。独立26邻接搜索通过次数',main())

"""Describe how retaining identical central HU changes differences coming from the flanking images."""
from pathlib import Path
import csv
import numpy as np
out=Path(__file__).resolve().parent
def main():
    images=np.load(out/'images.npy',mmap_mode='r')
    with np.load(out/'outcomes.npz') as a:
        names=list(a['conditions'].astype(str))
        case=a['case'].astype(str)
        site=a['site'].astype(str)
        sx,sy=a['sx'],a['sy']
        idx_n,idx_v=names.index('nodules'),names.index('vessel')
        p=a['proposal'][:,idx_n]; valid=a['valid'][:,idx_n]
        assert np.array_equal(p,a['proposal'][:,idx_v])
    x,y=np.mgrid[0:65,0:65]
    rows=[]
    for i in range(len(images)):
        for k in range(3):
            if not valid[i,k]:
                continue
            ends=p[i,k]
            distances=np.stack([np.hypot((x-ex)*sx[i],(y-ey)*sy[i]) for ex,ey in ends])
            disk=distances.min(0)<=3.5
            st=images[i,idx_n,0,disk]-images[i,idx_v,0,disk]
            ed=images[i,idx_n,k+1,disk]-images[i,idx_v,k+1,disk]
            rows.append(dict(case=case[i],site=site[i],candidate=k+1,baseline=float(np.mean(abs(st))),guided=float(np.mean(abs(ed)))))
    with (out/'邻层差异在候选端点的反映.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    # Give each site one vote; all rendered candidate pairs are present in most scenes.
    b=[];g=[]
    for s in np.unique(site):
        rs=[r for r in rows if r['site']==s]
        if rs:
            b.append(np.mean([r['baseline'] for r in rs]))
            g.append(np.mean([r['guided'] for r in rs]))
    print('Independent-of-ranking context contrast on blindly proposed two end disks, 3.5 mm radii.',flush=True)
    print('Site count, median standard HU, median guided HU, number with smaller differences',len(b),np.median(b),np.median(g),sum(np.array(g)<np.array(b)),flush=True)
if __name__=='__main__':main()

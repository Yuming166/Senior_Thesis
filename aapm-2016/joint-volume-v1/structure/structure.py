from pathlib import Path
import argparse
import csv
import numpy as np
from scipy.ndimage import label

OUT = Path(__file__).resolve().parent
BASE = OUT.parent
LEVELS = [.35, .5, .65]
ARMS = ['raw','axial_avg','standard','uncoupled','joint','twin','wrong']
GRID_X, GRID_Y = np.mgrid[:65,:65]

def write(name,rows):
    with (OUT/name).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)

def connectivity(field, mask, disks, threshold):
    binary = (field>=threshold)&mask[None]
    ids,_ = label(binary, np.ones((3,3,3),dtype='uint8'))
    at = [np.unique(ids[1][d]) for d in disks]
    at = [a[a>0] for a in at]
    if not all(len(a) for a in at):
        return 'missing'
    return 'connected' if np.intersect1d(*at,assume_unique=True).size else 'separate'

def setup():
    with np.load(BASE/'data/input.npz',allow_pickle=False) as a:
        raw=a['vols']; sites=a['site'];cases=a['case'];spacing=np.c_[a['sx'],a['sy']]
        assert list(a['conditions'])==['empty','nodules','vessel']
    with np.load(BASE/'data/reference.npz',allow_pickle=False) as r:
        ph=r['signal'][:,:,1:4];refs=r['reference'];points=r['xy_truth']
    assert raw.shape[2]==5 and np.array_equal(ph[:,1,1],ph[:,2,1])
    assert np.array_equal(refs[:,1,1],refs[:,2,1])
    assert len(np.unique(cases))==10 and len(np.unique(sites))==240
    assert np.allclose(raw[:,:,1:4]-raw[:,0:1,1:4],ph,atol=.001)
    samples=[]
    for i in range(len(sites)):
        sx,sy=spacing[i];mask=np.hypot((GRID_X-32)*sx,(GRID_Y-32)*sy)<=12
        xy=(slice(np.flatnonzero(mask.any(axis=1))[0],np.flatnonzero(mask.any(axis=1))[-1]+1),
            slice(np.flatnonzero(mask.any(axis=0))[0],np.flatnonzero(mask.any(axis=0))[-1]+1))
        disks=[(np.hypot((GRID_X-p[0])*sx,(GRID_Y-p[1])*sy)<=1.5)[xy] for p in points[i]]
        m=mask[xy]; true=-ph[i][:,:,xy[0],xy[1]]
        scale=min(float(true[1,1][d].max()) for d in disks)
        assert scale>0 and all(d.any() for d in disks)
        ground={f:[connectivity(true[c],m,disks,scale*f) for c in (1,2)] for f in LEVELS}
        samples.append((xy,m,disks,scale,ground))
    normal=raw[:,:,1:4]
    smooth=.25*raw[:,:,:3]+.5*raw[:,:,1:4]+.25*raw[:,:,2:]
    return normal,smooth,cases,sites,ph,refs,samples

def main(seed):
    raw,avg,cases,sites,ph,refs,samples=setup()
    sets=[];metrics=[]
    for arm in ARMS:
        if arm=='raw': imgs=raw
        elif arm=='axial_avg':imgs=avg
        else:
            imgs=np.load(BASE/f'render/{seed}/{arm}.npy',mmap_mode='r')
        assert imgs.shape==refs.shape
        for i,(xy,mask,disks,scale,ground) in enumerate(samples):
            frames=imgs[i][:,:,xy[0],xy[1]]
            ins=frames[:1]-frames
            for f in LEVELS:
                gt=ground[f];pred=[connectivity(ins[c],mask,disks,scale*f) for c in (1,2)]
                eligible=gt==['separate','connected']
                sets.append(dict(seed=seed,arm=arm,case=cases[i],site=sites[i],level=f,
                           gt_n=gt[0],gt_v=gt[1],out_n=pred[0],out_v=pred[1],
                           eligible=int(eligible),both=int(eligible and gt==pred),
                           separate_only=int(eligible and pred[0]=='separate'),connected_only=int(eligible and pred[1]=='connected'),
                           gt_match_n=int(gt[0]==pred[0]),gt_match_v=int(gt[1]==pred[1]),
                           missing_n=int(pred[0]=='missing'),missing_v=int(pred[1]=='missing')))
            resid=(frames[2]-frames[1])[:,mask].astype('float64')
            target=(ph[i,2]-ph[i,1])[:,xy[0],xy[1]][:,mask].astype('float64')
            reconstructed=resid[[0,2]]; ideal=target[[0,2]]
            den=np.sum(ideal*ideal); assert den>0
            error=abs(frames-refs[i][:,:,xy[0],xy[1]])[:,:,mask]
            dz=np.diff(frames,axis=1)-np.diff(refs[i][:,:,xy[0],xy[1]],axis=1)
            metrics.append(dict(seed=seed,arm=arm,case=cases[i],site=sites[i],
                       transfer=np.sum(reconstructed*ideal)/den,
                       relative_error=np.sqrt(np.sum((reconstructed-ideal)**2)/den),
                       false_center_HU=abs(resid[1]).mean(),reference_mae_empty=error[0].mean(),
                       reference_mae_nodules=error[1].mean(),reference_mae_vessel=error[2].mean(),
                       reference_mae_derivative=abs(dz[:,:,mask]).mean()))
    write(f'拓扑逐位置_{seed}.csv',sets);write(f'跨层形态逐位置_{seed}.csv',metrics)
    agg=[]; msum=[];ci=[]
    rng=np.random.default_rng(819)
    pats=np.unique(cases);boot=rng.integers(0,len(pats),(5000,len(pats)))
    fields=list(metrics[0])[4:]
    per={}
    for arm in ARMS:
        for f in LEVELS:
            sel=[e for e in sets if e['arm']==arm and e['level']==f]
            cols=['eligible','both','separate_only','connected_only','gt_match_n','gt_match_v','missing_n','missing_v']
            agg.append(dict(arm=arm,level=f,**{k:sum(e[k] for e in sel) for k in cols}))
            if f==.5:
                per[arm,'both']=np.array([sum(e['both'] for e in sel if e['case']==p) for p in pats])
                den=np.array([sum(e['eligible'] for e in sel if e['case']==p) for p in pats])
        for field in fields:
            per[arm,field]=np.array([np.mean([e[field] for e in metrics if e['arm']==arm and e['case']==p]) for p in pats])
        msum.append(dict(arm=arm,**{k:round(per[arm,k].mean(),5) for k in fields}))
    for base in ARMS:
        if base=='joint':continue
        for k in ['both',*fields]:
            delta=per['joint',k]-per[base,k]
            if k=='both':
                if den.sum()==0:continue
                point=delta.sum()/den.sum()
                boot_vals=delta[boot].sum(1)/np.maximum(den[boot].sum(1),1)
            else:
                point=delta.mean();boot_vals=delta[boot].mean(1)
            lo,hi=np.quantile(boot_vals,[.025,.975])
            ci.append(dict(comparison='joint-'+base,endpoint=k,estimate=point,lower=lo,upper=hi))
    write(f'拓扑汇总_{seed}.csv',agg);write(f'结构保真汇总_{seed}.csv',msum);write(f'结构配对区间_{seed}.csv',ci)
    print([z for z in agg if z['level']==.5]);print(msum)
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('seed',choices=['primary','repeat'])
    main(parser.parse_args().seed)

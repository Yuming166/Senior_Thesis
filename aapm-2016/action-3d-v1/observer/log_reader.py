"""Independent fixed-scale dark nodule-pair reader; geometry uses physical mm."""
from pathlib import Path
import argparse
import csv
import hashlib
import itertools
import numpy as np
from scipy.ndimage import gaussian_filter, maximum_filter
from scipy.stats import spearmanr
HERE=Path(__file__).resolve().parent
STUDY=HERE.parent
OLD=STUDY.parent/'action-evidence-v2'
CASES=['empty','nodules','vessel']
MODES=['standard','old','matched','wrong','center','twin']

def save(name, rows):
    with (HERE/name).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def find_pair(image, spacing):
    im=np.asarray(image,dtype=np.float64)
    if not np.all(np.isfinite(im)):
        raise ValueError('Nonfinite image')
    im=im-im.mean()
    channels=[]
    for scale in (1.3,2.4):
        sigma=scale/spacing
        channels.append(scale**2*(
            gaussian_filter(im,sigma,order=(2,0))/spacing[0]**2+
            gaussian_filter(im,sigma,order=(0,2))/spacing[1]**2))
    response=np.maximum(*channels)
    xx,yy=np.ogrid[:im.shape[0],:im.shape[1]]
    center=(np.array(im.shape)-1)/2
    search=np.hypot((xx-center[0])*spacing[0],(yy-center[1])*spacing[1])<=12.
    peaks=np.argwhere(search & (response>1e-6) & (response>=maximum_filter(response,size=3)))
    if len(peaks)>=2:
        vals=response[tuple(peaks.T)]
        ia,ib=np.triu_indices(len(peaks),k=1)
        d=np.linalg.norm((peaks[ia]-peaks[ib])*spacing,axis=1)
        ok=(d>=3.4)&(d<=16.)
        ia,ib=ia[ok],ib[ok]
        if len(ia):
            weak=np.minimum(vals[ia],vals[ib]);strong=np.maximum(vals[ia],vals[ib])
            order=np.lexsort((ib,ia,-strong,-weak))
            i=order[0]
            return weak[i],peaks[[ia[i],ib[i]]]
    return -1e6,np.full((2,2),-1)

def score_images(images,sp):
    n=len(images)
    score=np.empty((n,3))
    xy=np.empty((n,3,2,2),int)
    for i in range(n):
        for j in range(3):
            score[i,j],xy[i,j]=find_pair(images[i,j],sp[i])
    return score,xy

def geometry(xy,score,truth,sp):
    distances=np.linalg.norm((xy[:,:,:,None,:]-truth[:,None,None,:,:])*sp[:,None,None,None,:],axis=-1)
    err=np.minimum(np.maximum(distances[...,0,0],distances[...,1,1]),np.maximum(distances[...,0,1],distances[...,1,0]))
    return (score>-1e5)&(err<=3.5),err

def load_meta():
    with np.load(OLD/'data/scenes.npz') as d:
        return d['case'],d['site'],d['xy_truth'],np.c_[d['sx'],d['sy']]

def phantom():
    with np.load(OLD/'data/scenes.npz') as d:
        vol=d['vols'];truth=d['xy_truth'];spacing=np.c_[d['sx'],d['sy']]
    # identical central vessel and nodule images are explicitly checked.
    assert np.array_equal(vol[:,1,1],vol[:,2,1])
    center=vol[:,:,1]-vol[:,0:1,1]
    score,xy=score_images(center,spacing)
    g,_=geometry(xy,score,truth,spacing)
    assert np.all(score[:,0]<-1e5)
    assert np.array_equal(xy[:,1],xy[:,2]) and g[:,1].sum()>0
    result=[dict(条件=CASES[k],图块数=len(center),有可识别正双峰=int((score[:,k]>-1e5).sum()),双峰各落3点5毫米内=int(g[:,k].sum())) for k in range(3)]
    save('无噪声可用性.csv',result);print(result)

def sources(seed):
    rt=STUDY/'render'
    if seed=='primary':
        old=OLD/'render/images.npy'
    else:
        old=rt/'old_seed2_images.npy'
    return {**{mode:(old,{'standard':0,'old':1}[mode]) for mode in ('standard','old')},
            **{mode:(rt/mode/('seed2' if seed=='repeat' else '')/'images.npy',1) for mode in ('matched','wrong','center','twin')}}

def cache(seed, mode, image_path,rank,sp):
    out=HERE/f'peaks_{seed}_{mode}.npz'
    mtime=image_path.stat().st_mtime_ns
    if out.exists():
        d=np.load(out)
        if d['mtime']==mtime:
            return d['score'],d['xy']
    im=np.load(image_path,mmap_mode='r')
    assert im.shape==(len(sp),3,4,65,65)
    score,xy=score_images(im[:,:,rank],sp)
    np.savez_compressed(out,score=score,xy=xy,mtime=mtime)
    return score,xy

def threshold(score,cs,patient):
    pats=np.unique(cs);pos=pats.tolist().index(patient)
    same=pats[pos%2::2];cal=same[(same.tolist().index(patient)+1)%len(same)]
    return max(np.quantile(score[cs==cal,c],.90,method='inverted_cdf') for c in (0,2))

def primary_scores(seed,mode):
    tag=Path('seed2') if seed=='repeat' else Path('')
    fp=OLD/'render'/tag/'outcomes.npz' if mode in ('old','standard') else STUDY/'render'/mode/tag/'outcomes.npz'
    d=np.load(fp);k=0 if mode=='standard' else 1
    return d['score'][:,:,k],d['xy'][:,:,k]

def evaluate(seed,allow_partial=False):
    cs,sites,truth,sp=load_meta()
    read={}
    for mode,(path,rank) in sources(seed).items():
        if not path.exists():
            if allow_partial:continue
            raise FileNotFoundError(path)
        score,xy=cache(seed,mode,path,rank,sp)
        geo,err=geometry(xy,score,truth,sp)
        read[mode]=dict(score=score,xy=xy,geo=geo,err=err)
    if len(read)!=len(MODES):
        print('Cached',list(read),flush=True)
        return
    rows=[];cases=[];agreement=[];report=[];diffs=[]
    old=read['standard']; prim={}
    rng=np.random.default_rng(678);idx=rng.integers(0,10,(10000,10))
    for name, arm in read.items():
        ps,pxy=primary_scores(seed,name);g,_=geometry(pxy,ps,truth,sp)
        for j in [0,1,2]:
            agreement.append(dict(seed=seed,动作=name,条件=CASES[j],
                           两观察者评分秩相关=round(spearmanr(arm['score'][:,j],ps[:,j]).statistic,4),
                           两者均几何命中=int((g[:,j]&arm['geo'][:,j]).sum()),
                           一致几何分类=int((g[:,j]==arm['geo'][:,j]).sum())))
        # Freeze the operating thresholds derived in the first seed.
        for ref in [name,'standard']:
            if ref not in prim:
                path,rank=sources('primary')[ref];prim[ref]=cache('primary',ref,path,rank,sp)[0]
        for patient in np.unique(cs):
            take=cs==patient
            c0=threshold(prim['standard'],cs,patient)
            c=threshold(prim[name],cs,patient)
            for rule,cut in [('各动作患者外双负校准',c),('共用标准阈值',c0)]:
                alarm=(arm['score'][take]>cut)
                geo=arm['geo'][take]
                base_alarm=old['score'][take]>c0
                base_geo=old['geo'][take]
                det=alarm[:,1]&geo[:,1]; base_det=base_alarm[:,1]&base_geo[:,1]
                gains=(~base_geo[:,1])&geo[:,1]; losses=base_geo[:,1]&~geo[:,1]
                cases.append(dict(seed=seed,阈值=rule,动作=name,患者=patient,数=int(take.sum()),
                     几何正确=int(geo[:,1].sum()),几何纠正=int(gains.sum()),几何移错=int(losses.sum()),净纠正=int(gains.sum()-losses.sum()),
                     定位并报警=int(det.sum()),报警且定位新增=int((det&~base_det).sum()),报警且定位丢失=int((~det&base_det).sum()),
                     空背景报警=int(alarm[:,0].sum()),分叉任意报警=int(alarm[:,2].sum()),分叉同位误拆=int((geo[:,2]&alarm[:,2]).sum())))
    for name in read:
        for rule in ['各动作患者外双负校准','共用标准阈值']:
            a=[r for r in cases if r['阈值']==rule and r['动作']==name]
            report.append(dict(seed=seed,阈值=rule,动作=name,**{k:sum(r[k] for r in a) for k in list(a[0])[4:]}))
    for ref in ['standard','old','wrong','center','twin']:
        for col in ['净纠正','定位并报警','空背景报警','分叉同位误拆']:
            def arr(name):return np.array([r[col] for r in cases if r['动作']==name and r['阈值']=='各动作患者外双负校准'])
            diff=arr('matched')-arr(ref);low,high=np.quantile(diff[idx].mean(1),[.025,.975])
            diffs.append(dict(seed=seed,比较='matched-'+ref,指标=col,总差=int(diff.sum()),患者均差=diff.mean(),区间低=low,区间高=high))
    save(f'双尺度观察者汇总_{seed}.csv',report)
    save(f'双尺度观察者逐患者_{seed}.csv',cases)
    save(f'观察者一致性_{seed}.csv',agreement)
    save(f'患者配对差_{seed}.csv',diffs)
    for item in report:
        if item['阈值']=='各动作患者外双负校准':print(item)
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=['phantom','primary','repeat']);parser.add_argument('--partial',action='store_true')
    a=parser.parse_args()
    if a.command=='phantom':phantom()
    else:evaluate(a.command,a.partial)

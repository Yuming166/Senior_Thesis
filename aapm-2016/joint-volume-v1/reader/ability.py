"""Post-hoc reader diagnostic, preserving original blind/operating-point data."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import csv
import numpy as np
from scipy.ndimage import map_coordinates
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score
from extract import HERE, BASE, origin, load_volume, cache_path, responses, maps, features, track
def read(name):
    with name.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def save(name,arr):
    with (HERE/name).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(arr[0]));w.writeheader();w.writerows(arr)
def known(item):
    seed,mode=item
    if mode=='template' and seed=='repeat':return
    fpath=HERE/f'oracle_{seed}_{mode}.npz'
    if fpath.exists():return
    vol=load_volume(seed,mode); cs,site,spacing=origin()
    with np.load(BASE/'data/reference.npz') as f:truth=f['xy_truth']
    XX=np.empty((len(cs),2,33))
    for i,sp in enumerate(spacing):
        pq=truth[i]
        for j,typ in enumerate((1,2)):
            image=vol[i,typ].astype('float32');log=responses(image,sp)
            consensus=.5*log[1]+.25*(log[0]+log[2])
            score=map_coordinates(consensus,pq.T,order=1,mode='nearest').min()
            m=maps(image,sp)
            XX[i,j]=np.r_[*features(m,*pq,sp),track(m[0],pq,sp),score]
    np.savez_compressed(fpath,X=XX)
def main():
    modes=('template','standard','uncoupled','joint','twin')
    items=[(s,m) for s in ('primary','repeat') for m in modes if not (s=='repeat' and m=='template')]
    with ProcessPoolExecutor(max_workers=6) as pool:list(pool.map(known,items))
    cs,sites,spacing=origin()
    f=np.load(BASE/'data/reference.npz');truth=f['xy_truth']
    folds={r['test_case']:r for r in read(BASE.parent/'action-evidence-v2/policy/folds.csv') if r['policy']=='standard'}
    obs={}
    for seed,m in items:
        d=np.load(cache_path(seed,m));xy=d['coords'][:,:,1]
        dd=np.linalg.norm((xy[...,None,:]-truth[:,None,None,:,:])*spacing[:,None,None,None,:],axis=-1)
        err=np.minimum(np.maximum(dd[...,0,0],dd[...,1,1]),np.maximum(dd[...,0,1],dd[...,1,0]))
        obs[seed,m]={'blind':d['volume'],'known':np.load(HERE/f'oracle_{seed}_{m}.npz')['X'],'geo':(err<=3.5)&(xy[:,:,0,0]>=0)}
    rows=[]
    for ca,fold in folds.items():
        te=cs==ca;tr=np.isin(cs,fold['training_cases'].split('|'));std=obs['primary','standard']
        up=std['blind'][tr];target=(std['geo'][tr]&np.array([False,True,False])).ravel()
        mainfit=make_pipeline(StandardScaler(),LogisticRegression(C=.2,class_weight='balanced',max_iter=600)).fit(up.reshape(len(target),-1),target)
        for position in ('blind','known'):
            models=[('frozen_main',mainfit)]
            for trainmode in ('standard','template'):
                X=obs['primary',trainmode][position][tr]
                pair=X[:,1:3] if position=='blind' else X
                delta=pair[:,0]-pair[:,1];both=np.concatenate((delta,-delta))
                model=make_pipeline(StandardScaler(with_mean=False),LogisticRegression(C=.2,fit_intercept=False,max_iter=600)).fit(both,np.repeat([1,0],len(delta)))
                models.append(('paired_rank_'+trainmode,model))
            for modelname,model in models:
                for (seed,mode),zz in obs.items():
                    X=zz[position][te]
                    X=X[:,1:3] if position=='blind' else X
                    score=model.decision_function(X.reshape(-1,33)).reshape(-1,2)
                    if position=='blind' and modelname=='frozen_main':
                        # Existing pipeline rejects rows without a returned pair.
                        valid=(X!=0).any(2)
                        score[~valid]=-1e6
                    auc=roc_auc_score(np.tile([1,0],len(X)),score.ravel())
                    po=np.mean((score[:,0]>score[:,1])+.5*(score[:,0]==score[:,1]))
                    rows.append(dict(training=modelname,position=position,seed=seed,mode=mode,case=ca,auc=auc,paired_order=po))
    save('事后读者能力逐患者.csv',rows)
    index={}
    for r in rows:
        k=tuple(r[i] for i in ('training','position','seed','mode'))
        index.setdefault(k,[]).append(r)
    overview=[];diffs=[]
    rs=np.random.default_rng(735);bs=rs.integers(0,10,(10000,10))
    for k,arr in index.items():
        out=dict(zip(('training','position','seed','mode'),k))
        for metric in ('auc','paired_order'):
            values=np.array([v[metric] for v in arr]);lo,hi=np.quantile(values[bs].mean(1),[.025,.975]);out[metric]=round(values.mean(),5)
            out[metric+'_low']=round(lo,5);out[metric+'_high']=round(hi,5)
            if k[3]=='joint':
                ref=index[(*k[:3],'uncoupled')]
                diff=values-np.array([v[metric] for v in ref]);lo,hi=np.quantile(diff[bs].mean(1),[.025,.975])
                diffs.append(dict(**dict(zip(('training','position','seed'),k[:3])),metric=metric,delta=round(diff.mean(),5),low=round(lo,5),high=round(hi,5)))
        overview.append(out)
    save('事后读者能力.csv',overview);save('事后读者配对区间.csv',diffs)
    print(*[r for r in overview if r['training']=='frozen_main' and r['mode'] in ('template','uncoupled','joint')],sep='\n')
if __name__=='__main__':main()

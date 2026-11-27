from pathlib import Path
import csv
import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from extract import BASE,HERE,origin,cache_path

MODES=('raw','linear','standard','uncoupled','joint','twin','wrong','template')
SEEDS=('primary','repeat'); READERS=('center','volume')

def save(name,rs):
    with (HERE/name).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rs[0]));w.writeheader();w.writerows(rs)
def read(p):
    with p.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def threshold(x):
    return max(np.quantile(x[:,t],.9,method='inverted_cdf') for t in (0,2))
def evaluate():
    cs,sites,spacing=origin();n=len(cs);patients=np.unique(cs)
    with np.load(BASE/'data/reference.npz') as f:
        truth=f['xy_truth'];assert np.array_equal(sites,f['site'])
    folds={r['test_case']:r for r in read(BASE.parent/'action-evidence-v2/policy/folds.csv') if r['policy']=='standard'}
    observations={}
    for seed in SEEDS:
        for mode in MODES:
            with np.load(cache_path(seed,mode)) as f:
                assert np.array_equal(sites,f['sites'])
                xy=f['coords']
                # xy: location,condition,reader,endpoint,coordinate
                dd=np.linalg.norm((xy[...,None,:]-truth[:,None,None,None,:,:])*spacing[:,None,None,None,None,:],axis=-1)
                err=np.minimum(np.maximum(dd[...,0,0],dd[...,1,1]),np.maximum(dd[...,0,1],dd[...,1,0]))
                for g,reader in enumerate(READERS):
                    valid=xy[:,:,g,0,0]>=0
                    observations[seed,mode,reader]={'x':f[reader], 'err':err[:,:,g],
                                'xy':xy[:,:,g],'geo':valid&(err[:,:,g]<=3.5),'valid':valid,
                                'score':np.full((n,3),np.nan),'cut':np.zeros(n),'std_cut':np.zeros(n)}
    for p in patients:
        test=cs==p;train=np.isin(cs,folds[p]['training_cases'].split('|'));cal=cs==folds[p]['calibration_case']
        assert train.sum()==72 and cal.sum()==24 and not (train&test).any()
        for reader in READERS:
            std=observations['primary','standard',reader]
            y=std['geo']&np.array([False,True,False])
            target=y[train].ravel()
            classifier=None
            if len(np.unique(target))==2:
                classifier=make_pipeline(StandardScaler(),LogisticRegression(C=.2,class_weight='balanced',max_iter=600))
                classifier.fit(std['x'][train].reshape(len(target),-1),target)
            def apply(item,mask):
                sh=item['valid'][mask].shape
                pr=(np.zeros(sh) if classifier is None else classifier.decision_function(item['x'][mask].reshape(np.prod(sh),-1)).reshape(sh))
                pr[~item['valid'][mask]]=-1.e6
                return pr
            common=threshold(apply(std,cal))
            for mode in MODES:
                own=threshold(apply(observations['primary',mode,reader],cal)) if mode!='template' else common
                for seed in SEEDS:
                    v=observations[seed,mode,reader];v['score'][test]=apply(v,test);v['cut'][test]=own;v['std_cut'][test]=common
    detailed=[];patient_rows=[];cal_rows=[];valid_rows=[]
    for (seed,mode,reader),obs in observations.items():
        assert np.isfinite(obs['score']).all()
        red=observations[seed,'uncoupled',reader]
        if mode=='template' and seed=='repeat':continue
        own_cohort=threshold(obs['score']);rc=threshold(red['score'])
        for i,site in enumerate(sites):
            for j,t in enumerate(('empty','nodules','vessel')):
                a=obs['xy'][i,j].ravel()
                detailed.append(dict(seed=seed,mode=mode,reader=reader,case=cs[i],site=str(site),scenario=t,
                         score=obs['score'][i,j],threshold=obs['cut'][i],localized=int(obs['geo'][i,j]),
                         correct_and_reported=int(obs['geo'][i,j] and obs['score'][i,j]>obs['cut'][i]),x1=int(a[0]),y1=int(a[1]),x2=int(a[2]),y2=int(a[3])))
        for rule in ('own','shared','retrospective'):
            step={'own':obs['cut'],'shared':obs['std_cut'],'retrospective':np.full(n,own_cohort)}[rule]
            rp={'own':red['cut'],'shared':red['std_cut'],'retrospective':np.full(n,rc)}[rule]
            alarm=obs['score']>step[:,None];base_alarm=red['score']>rp[:,None]
            geo=obs['geo'];base_geo=red['geo']
            for p in patients:
                m=cs==p
                correct=geo[m,1]&alarm[m,1];baseline=base_geo[m,1]&base_alarm[m,1]
                # AUROC on *all* nodule vs vessel scenarios, not only known localizations.
                ys=np.ones(m.sum()*2,dtype=int);ys[m.sum():]=0
                val=obs['score'][m]
                a=roc_auc_score(ys,np.r_[val[:,1],val[:,2]])
                pair=np.mean((val[:,1]>val[:,2])+.5*(val[:,1]==val[:,2]))
                patient_rows.append(dict(seed=seed,mode=mode,reader=reader,rule=rule,case=p,n=m.sum(),
                    geom=geo[m,1].sum(),gains=(geo[m,1]&~base_geo[m,1]).sum(),losses=(~geo[m,1]&base_geo[m,1]).sum(),
                    net_geom=geo[m,1].sum()-base_geo[m,1].sum(),hits=correct.sum(),new_hits=(correct&~baseline).sum(),lost_hits=(~correct&baseline).sum(),
                    net_hits=correct.sum()-baseline.sum(),empty_alarm=alarm[m,0].sum(),vessel_alarm=alarm[m,2].sum(),
                    vessel_split=(alarm[m,2]&geo[m,2]).sum(),auc=a,paired_order=pair))
    save('逐场景盲搜.csv',detailed); save('逐患者读数.csv',patient_rows)
    index={}
    for p in patient_rows:
        key=tuple(p[k] for k in ('seed','mode','reader','rule'))
        index.setdefault(key,[]).append(p)
    rows=[]
    for (seed,mode,reader,rule), group in index.items():
        vals={}
        for col in list(group[0])[5:]:
            nums=[p[col] for p in group]
            vals[col]=round(np.mean(nums),5) if col in ('auc','paired_order') else int(sum(nums))
        rows.append(dict(seed=seed,mode=mode,reader=reader,rule=rule,**vals))
    save('盲读汇总.csv',rows)
    contrasts=[]
    rng=np.random.default_rng(278); bs=rng.integers(0,10,(10000,10))
    for seed in SEEDS:
        for reader in READERS:
            for rule in ('own','shared','retrospective'):
                lhs=index[seed,'joint',reader,rule]
                for base in ('standard','uncoupled','twin','wrong','raw','linear','center_only'):
                    rhs=index[(seed,base if base!='center_only' else 'joint', reader if base!='center_only' else 'center',rule)]
                    for col in ('net_geom','hits','empty_alarm','vessel_alarm','vessel_split','auc'):
                        diff=np.array([x[col]-y[col] for x,y in zip(lhs,rhs,strict=True)])
                        lo,hi=np.quantile(diff[bs].mean(axis=1),[.025,.975])
                        contrasts.append(dict(seed=seed,reader=reader,rule=rule,joint_vs=base,col=col,
                                              total_diff=round(diff.sum(),5),diff_per_patient=round(diff.mean(),5),low=round(lo,5),high=round(hi,5)))
    save('患者配对比较.csv',contrasts)
    for z in rows:
        if z['reader']=='volume' and z['rule']=='own':print(z)
if __name__=='__main__':evaluate()

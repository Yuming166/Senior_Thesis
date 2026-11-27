from pathlib import Path
import csv
import sys
import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge

OUT=Path(__file__).resolve().parent
ROOT=OUT.parent
sys.path.insert(0,str(ROOT.parent/'feedback-evidence-v1/pilot'))
from pilot import maps,features

POLICIES=['standard','first_edit','center','matched','wrong','matched_model_wrong']

def save(name, rows):
    with (OUT/name).open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def text_array(a):
    return a.astype(str)

def design_features(vol, proposals, available, cases, sites, spacing):
    n,s,k=available.shape
    # One common alternate context per recipient site, independent of its condition.
    donor=np.empty(n,dtype=int)
    donor_type=np.empty(n,dtype=int)
    rng=np.random.default_rng(650208)
    for p in sorted(set(cases)):
        ix=np.flatnonzero(cases==p)
        perm=rng.permutation(ix)
        donor[perm]=np.roll(perm,int(rng.integers(1,len(perm))))
        donor_type[ix]=rng.permutation(np.arange(len(ix))%s)
    assert np.all(np.arange(n)!=donor) and np.all(cases==cases[donor])
    cache={'center':np.zeros((n,s,k,11)), 'matched': np.zeros((n,s,k,28)), 'wrong':np.zeros((n,s,k,28))}
    for i in range(n):
        alt=maps(vol[donor[i],donor_type[i]],spacing[i])
        for j in range(s):
            obs=maps(vol[i,j],spacing[i])
            alt_current=[np.stack([b[0],a[1],b[2]]) for a,b in zip(obs,alt)]
            for h in np.flatnonzero(available[i,j]):
                p,q=proposals[i,j,h]
                c,z,x=features(obs,p,q,spacing[i])
                c2,z2,x2=features(alt_current,p,q,spacing[i])
                np.testing.assert_allclose(c,c2)
                rank=(h+1)/k
                cache['center'][i,j,h]=np.r_[c,rank]
                cache['matched'][i,j,h]=np.r_[c,z,x,rank]
                cache['wrong'][i,j,h]=np.r_[c,z2,x2,rank]
    for key in cache:
        assert np.isfinite(cache[key]).all()
    save('negative_context_mapping.csv',[{'case':cases[i],'site':sites[i],'donor':sites[donor[i]],'donor_condition_index':donor_type[i]} for i in range(n)])
    return cache

def paired_error(predicted,truth,spacing):
    distances=np.linalg.norm((predicted[...,None,:]-truth[:,None,None,None,:,:])*spacing[:,None,None,None,None,:],axis=-1)
    return np.minimum(np.maximum(distances[:,:,:,0,0],distances[:,:,:,1,1]),np.maximum(distances[:,:,:,0,1],distances[:,:,:,1,0]))

def budget_threshold(x_empty,x_vessel):
    return max(np.quantile(x,.90,method='inverted_cdf') for x in (x_empty,x_vessel))

def take(matrix,action):
    return np.take_along_axis(matrix,action[...,None],axis=2)[...,0]

def score_fold(training, available, X, diff, baseline, inference_X=None):
    n,s,k=available.shape
    if baseline=='standard':
        return np.zeros((n,s),dtype=int)
    if baseline=='first_edit':
        return np.argmax(available,axis=2)+available.any(axis=2).astype(int)
    ok=available & training[:,None,None]
    reg=make_pipeline(StandardScaler(),Ridge(alpha=50))
    reg.fit(X[ok],diff[ok])
    observable=X if inference_X is None else inference_X
    estimates=reg.predict(observable.reshape(-1,observable.shape[-1])).reshape(n,s,k)
    estimates[~available]=-np.inf
    return np.argmax(np.concatenate([np.zeros((n,s,1)),estimates],axis=2),axis=2)

def run():
    with np.load(ROOT/'data/scenes.npz',allow_pickle=False) as f:
        vol=f['vols']; cs=text_array(f['case']); sites=text_array(f['site'])
        cond=text_array(f['conditions']).tolist(); truth=f['xy_truth']; spacing=np.c_[f['sx'],f['sy']]
    with np.load(ROOT/'render/outcomes.npz',allow_pickle=False) as f:
        available=f['valid'].astype(bool); proposals=f['proposal'].astype(float); xy=f['xy'].astype(float); scores=f['score'].astype(float)
        if 'site' in f: assert np.array_equal(sites,text_array(f['site']))
        if 'conditions' in f: assert cond==text_array(f['conditions']).tolist()
    n,s,k=available.shape
    assert cond==['empty','nodules','vessel'] and k==3 and vol.shape[:2]==(n,s)
    assert np.array_equal(vol[:,1,1],vol[:,2,1])
    assert np.array_equal(available[:,1],available[:,2])
    assert np.array_equal(proposals[:,1][available[:,1]],proposals[:,2][available[:,2]])
    assert len(np.unique(sites))==n
    assert scores.shape==(n,s,k+1) and xy.shape==(n,s,k+1,2,2)
    cache=design_features(vol,proposals,available,cs,sites,spacing)
    for name in ('center','wrong'):
        np.testing.assert_array_equal(cache[name][:,1],cache[name][:,2])
    err=paired_error(xy,truth,spacing)
    geo=((scores>-99)&np.isfinite(scores)&np.isfinite(err)&(err<=3.5))
    patients=np.unique(cs)
    assert len(patients)==10
    outputs=[]; foldinfo=[]
    for number,p in enumerate(patients):
        fold=patients[number%2::2]
        pc=fold[(list(fold).index(p)+1)%len(fold)]
        tr=np.isin(cs,[c for c in fold if c not in (p,pc)])
        ca=cs==pc
        tst=cs==p
        assert len(np.unique(cs[tr]))==3 and not (tr&ca|tr&tst|ca&tst).any()
        tr_cut=budget_threshold(scores[tr,0,0],scores[tr,2,0])
        alarm=(scores>tr_cut).astype(float)
        util=np.zeros_like(scores)
        util[:,0]=-alarm[:,0]; util[:,1]=geo[:,1].astype(float)
        util[:,2]=-0.5*alarm[:,2]*(1+geo[:,2].astype(float))
        diff=util[:,:,1:]-util[:,:,:1]
        sh_cut=budget_threshold(scores[ca,0,0],scores[ca,2,0])
        for policy in POLICIES:
            if policy=='matched_model_wrong':
                act=score_fold(tr,available,cache['matched'],diff,policy,cache['wrong'])
            else:
                act=score_fold(tr,available,cache.get(policy),diff,policy)
            if policy!='matched': assert np.array_equal(act[tst,1],act[tst,2])
            sel=take(scores,act)
            arm_cut=budget_threshold(sel[ca,0],sel[ca,2])
            foldinfo.append(dict(test_case=p,calibration_case=pc,training_cases='|'.join(np.unique(cs[tr])),
                                policy=policy,train_threshold=tr_cut,shared_threshold=sh_cut,policy_threshold=arm_cut,
                                cal_empty=len(sel[ca,0]),cal_vessel=len(sel[ca,2])))
            for i in np.flatnonzero(tst):
                for j,name in enumerate(cond):
                    a=act[i,j]
                    coords=xy[i,j,a]
                    outputs.append(dict(case=p,site=sites[i],condition=name,policy=policy,action=a,
                                        score=scores[i,j,a],x1=coords[0,0],y1=coords[0,1],x2=coords[1,0],y2=coords[1,1],
                                        error_mm=err[i,j,a],geo=int(geo[i,j,a]),threshold_shared=sh_cut,threshold_separate=arm_cut))
    save('decisions.csv',outputs); save('folds.csv',foldinfo)
    eval_rows(outputs)

def eval_rows(outputs):
    cases=sorted(set(r['case'] for r in outputs))
    standard={(r['site'],r['condition']):r for r in outputs if r['policy']=='standard'}
    cohort={p:budget_threshold(*[[r['score'] for r in outputs if r['policy']==p and r['condition']==c] for c in ('empty','vessel')]) for p in POLICIES}
    stats=[]
    def fired(row,rule):
        t=cohort[row['policy']] if rule=='pooled_diagnostic' else row['threshold_'+rule]
        return row['score']>t
    for rule in ('shared','separate','pooled_diagnostic'):
        for p in POLICIES:
            for ca in cases:
                ss=[r for r in outputs if r['case']==ca and r['policy']==p]
                nd=[r for r in ss if r['condition']=='nodules']
                vs=[r for r in ss if r['condition']=='vessel']
                blank=[r for r in ss if r['condition']=='empty']
                st=[standard[(r['site'],r['condition'])] for r in nd]
                pairs=list(zip(nd,st))
                def hit(r):return bool(r['geo'] and fired(r,rule))
                gain=sum(r['geo'] and not b['geo'] for r,b in pairs)
                loss=sum(b['geo'] and not r['geo'] for r,b in pairs)
                nongain=sum(hit(r) and not hit(b) for r,b in pairs)
                nonloss=sum(hit(b) and not hit(r) for r,b in pairs)
                stats.append(dict(rule=rule,policy=p,case=ca,sites=len(nd),edits=sum(r['action']!=0 for r in ss),
                     nodule_geo=sum(r['geo'] for r in nd),geo_gains=gain,geo_losses=loss,net_geo=gain-loss,
                     detected_nodules=sum(map(hit,nd)),detected_gains=nongain,detected_losses=nonloss,
                     new_alarm_already_localized=sum(hit(r) and b['geo'] and not hit(b) for r,b in pairs),
                     lost_alarm_still_localized=sum(hit(b) and r['geo'] and not hit(r) for r,b in pairs),
                     empty_alarms=sum(fired(r,rule) for r in blank),vessel_alarms=sum(fired(r,rule) for r in vs),
                     vessel_false_pair=sum(map(hit,vs)),vessel_geometry=sum(r['geo'] for r in vs),
                     nodule_vessel_different_actions=sum(x['action']!=y['action'] for x,y in zip(nd,vs,strict=True))))
    assert len(stats)==3*len(POLICIES)*len(cases)
    save('patient_counts.csv',stats)
    cols=list(stats[0])[3:]
    aggregate=[]
    for rule in ('shared','separate','pooled_diagnostic'):
        for p in POLICIES:
            part=[r for r in stats if r['rule']==rule and r['policy']==p]
            agg={k:sum(z[k] for z in part) for k in cols}
            aggregate.append(dict(rule=rule,policy=p,**agg))
    save('总结果.csv',aggregate)
    rng=np.random.default_rng(7261); boot=rng.integers(0,len(cases),size=(5000,len(cases)))
    diffs=[]
    for rule in ('shared','separate'):
        for a,b in [('matched','wrong'),('matched','matched_model_wrong'),('matched','center'),('matched','standard'),('wrong','standard'),('center','standard')]:
            aa=[r for r in stats if r['rule']==rule and r['policy']==a]
            bb=[r for r in stats if r['rule']==rule and r['policy']==b]
            for col in ['net_geo','detected_nodules','empty_alarms','vessel_false_pair','vessel_alarms','vessel_geometry']:
                dif=np.array([u[col]-v[col] for u,v in zip(aa,bb,strict=True)])
                lo,hi=np.quantile(dif[boot].mean(axis=1),[.025,.975])
                diffs.append(dict(rule=rule,arm=a,baseline=b,metric=col,total_diff=dif.sum(),per_patient=dif.mean(),low=lo,high=hi))
    save('配对患者区间.csv',diffs)
    for r in aggregate:
        print(r)
if __name__=='__main__':run()

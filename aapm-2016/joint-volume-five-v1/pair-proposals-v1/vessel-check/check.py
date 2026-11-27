import sys,csv
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
P=Path(__file__).resolve().parent
B=P.parents[1]
sys.path.insert(0,str(P.parent/'rerank'))
from score_pairs import load, read_csv, fit_models, choose, all_scores, SCENARIOS, MODES, SEEDS

def write(name,rows):
    with (P/name).open('w',encoding='utf-8-sig',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=list(rows[0]));wr.writeheader();wr.writerows(rows)

def fit(std,tr):
    val=std['geo'][tr,1:,:5]
    x=std['x'][tr,1:,:5][val]
    n=val.sum(2,keepdims=True)
    w=np.broadcast_to(1/np.maximum(n,1),val.shape)[val]
    y=np.broadcast_to(np.array([True,False])[None,:,None],val.shape)[val]
    bw=w.copy()
    for u in [0,1]:
        mask=y==u
        bw[mask]*=w.sum()*.5/w[mask].sum()
    model=make_pipeline(StandardScaler(),LogisticRegression(C=.2,max_iter=600))
    model.fit(x,y,standardscaler__sample_weight=w,logisticregression__sample_weight=bw)
    return model,int(y.sum()),int((~y).sum())

def scores(reranker,aux,item,mask):
    ix,first,ok=choose(all_scores(reranker,item,mask),5)
    x=np.take_along_axis(item['x'][mask],ix[...,None,None],axis=2)[:,:,0]
    y=aux.decision_function(x.reshape(-1,55)).reshape(first.shape)
    combined=-np.logaddexp(0,-first)-np.logaddexp(0,-y)
    combined[~ok]=-1.e6
    return ix,first,combined

def midpoint(e):
    s=np.sort(e)[::-1]
    assert s[1]>s[2]
    return (s[1]+s[2])*.5

def main():
    with np.load(B/'data/input.npz') as f: cases,sites,sp=f['case'],f['site'],np.c_[f['sx'],f['sy']]
    with np.load(B/'data/reference.npz') as f:t=f['xy_truth']
    ref=load('primary','standard',sites,sp,t)
    data={(seed,mode):load(seed,mode,sites,sp,t) for seed in SEEDS for mode in MODES}
    old={(r['seed'],r['mode'],r['site'],r['scenario']):r for r in read_csv(P.parent/'rerank'/'逐场景重排.csv') if r['learner']=='rerank' and r['K']=='5'}
    folds={r['test_case']:r for r in read_csv(B.parent/'action-evidence-v2/policy/folds.csv') if r['policy']=='standard'}
    rows=[]
    for case in np.unique(cases):
        test=cases==case;info=folds[case]
        tr=np.isin(cases,info['training_cases'].split('|'))
        ca=cases==info['calibration_case']
        assert (tr.astype(int)+ca+test).max()==1
        ranker=fit_models(ref,tr)[0]['rerank']
        aux,p,n=fit(ref,tr)
        for mode in MODES:
            _,baseline,combined=scores(ranker,aux,data['primary',mode],ca)
            cuts=[midpoint(x[:,0]) for x in (baseline,combined)]
            for seed in SEEDS:
                item=data[seed,mode]
                ix,base,comb=scores(ranker,aux,item,test)
                geo=np.take_along_axis(item['geo'][test],ix[...,None],axis=-1)[...,0]
                for j,i in enumerate(np.flatnonzero(test)):
                    for h,scenario in enumerate(SCENARIOS):
                        prev=old.pop((seed,mode,sites[i],scenario))
                        assert int(prev['selected_rank'])==ix[j,h]+1
                        np.testing.assert_allclose(base[j,h],float(prev['score']),rtol=0,atol=1e-7)
                        assert geo[j,h]==int(prev['localized'])
                for name,s,cut in zip(['K5','K5_形态复核'],[base,comb],cuts):
                    for rule,threshold in [('matched_2',midpoint(s[:,0])),('calibrated',cut)]:
                        alarm=s>threshold
                        rows.append(dict(seed=seed,mode=mode,rule=rule,learner=name,case=case,
                            hits=int((alarm[:,1]&geo[:,1]).sum()),empty=int(alarm[:,0].sum()),
                            vessel=int(alarm[:,2].sum()),split=int((alarm[:,2]&geo[:,2]).sum()),
                            train_nod=p,train_ves=n,threshold=threshold))
    assert not old
    write('逐例复核.csv',rows)
    groups={}
    for row in rows:
        grp=tuple(row[k] for k in ['seed','mode','rule','learner'])
        groups.setdefault(grp,[]).append(row)
    res=[]
    for key,rs in groups.items():
        tab=dict(zip(['seed','mode','rule','learner'],key))
        tab.update({k:sum(r[k] for r in rs) for k in ['hits','empty','vessel','split']})
        res.append(tab)
    write('血管复核汇总.csv',res)

if __name__=='__main__':main()

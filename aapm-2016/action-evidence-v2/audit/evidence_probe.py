"""Post-hoc mechanism check using pre-edit features; no generation decisions or parameter selection."""
from pathlib import Path
import csv
import sys
import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from check_geometry import BASE,save
sys.path.insert(0,str(BASE.parent/'feedback-evidence-v1/pilot'))
from pilot import maps,features

def main():
    s=np.load(BASE/'data/scenes.npz'); r=np.load(BASE/'render/outcomes.npz')
    f=lambda m,p,q,sp:np.concatenate(features(m,p,q,sp))
    cs=s['case']; n=len(cs); v=s['vols']; truth=s['xy_truth']
    props=r['proposal']; spacing=np.c_[s['sx'],s['sy']]
    assert r['valid'].all()
    features_raw={name:[] for name in ['blind_a','center','oracle']}
    for i in range(n):
        for j in [1,2]:
            m=maps(v[i,j],spacing[i])
            z=np.concatenate([f(m,p,q,spacing[i]) for p,q in props[i,j]])
            a,b=truth[i]; ora=f(m,a,b,spacing[i])
            features_raw['blind_a'].append(z)
            features_raw['center'].append(np.reshape(z,(3,27))[:,:10].ravel())
            features_raw['oracle'].append(ora)
    tags=np.tile([1,0],n)
    ca=np.repeat(cs,2)
    pats=np.unique(ca)
    rows=[]
    for name,lst in features_raw.items():
        X=np.stack(lst)
        for i,p in enumerate(pats):
            # Use same 3 policy-training patients, for comparability, excluding same calibration patient.
            fold=pats[i%2::2]
            pc=fold[(list(fold).index(p)+1)%len(fold)]
            tr=np.isin(ca,[q for q in fold if q not in (p,pc)]);te=ca==p
            model=make_pipeline(StandardScaler(),LogisticRegression(C=.2,max_iter=600))
            model.fit(X[tr],tags[tr])
            scores=model.decision_function(X[te]).reshape(-1,2)
            # Enforce analytically exact ties on duplicated feature vectors (BLAS accumulation can vary by row).
            identical=np.all(X[te][::2]==X[te][1::2],axis=1)
            scores[identical,1]=scores[identical,0]
            paired=np.mean((scores[:,0]>scores[:,1])+.5*(scores[:,0]==scores[:,1]))
            rows.append(dict(feature=name,patient=p,auc=roc_auc_score(tags[te],scores.ravel()),paired_order=paired))
    save('事后形态可辨性逐病例.csv',rows)
    rng=np.random.default_rng(47); ix=rng.integers(0,10,(5000,10))
    summary=[]
    for name in features_raw:
        rr=[q for q in rows if q['feature']==name]
        row={'特征坐标':name}
        for key in ['auc','paired_order']:
            values=np.array([q[key] for q in rr]);lo,hi=np.quantile(values[ix].mean(1),[.025,.975])
            row[key]=round(values.mean(),4);row[key+'_low']=round(lo,4);row[key+'_high']=round(hi,4)
        summary.append(row)
    save('事后形态可辨性.csv',summary)
    print(summary)
if __name__=='__main__':main()

from pathlib import Path
import sys,csv
import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
OUT=Path(__file__).resolve().parent
DATA=OUT.parents[1]
sys.path.insert(0,str(OUT.parent/'location'))
from audit import blind_pairs,paired_error
sys.path.insert(0,str(DATA/'feedback-evidence-v1/pilot'))
from pilot import bg, types, synthsignals, maps, features
from topology import filt

def save(name,rows):
    with (OUT/name).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

def prepare():
    ds=[]
    cases=bg['case']; patient_data=bg['q']
    for i,case in enumerate(cases):
        s=bg['site'][i]
        spacing=np.array([bg['sx'][i],bg['sy'][i]],float)
        signals,truth,_,_=synthsignals(str(s),*spacing,int(np.sum(cases[:i]==case)))
        for j,t in enumerate(types):
            v=patient_data[i]+signals[j]
            response=(filt(v[1:2],3.6,*spacing)-filt(v[1:2],1.15,*spacing))[0]
            pairs=blind_pairs(response,spacing)
            assert len(pairs)>0
            m=maps(v,spacing)
            for n,pair in enumerate(pairs,1):
                c,z,cz=features(m,*pair,spacing)
                ok=paired_error(pair,truth,spacing)<=3.5
                ds.append((str(case),str(s),t,n,ok,c,np.r_[c,z,cz]))
    return ds

def main():
    ds=prepare()
    patient,site,condition,rank,valid=[np.array([r[i] for r in ds]) for i in range(5)]
    y=(condition=='two')&valid
    groups=np.unique(patient)
    all_results=[]
    for k in [1,3,5]:
        for label,ix in [('中心',5),('中心和邻层',6)]:
            X=np.stack([r[ix] for r in ds]); use=rank<=k
            for n,p in enumerate(groups):
                cal=np.isin(patient,[groups[(n+1)%10],groups[(n+2)%10]])
                test=patient==p
                tr=(~(cal|test))&use
                model=make_pipeline(StandardScaler(),LogisticRegression(C=.1,class_weight='balanced',max_iter=600))
                model.fit(X[tr],y[tr])
                ixte=np.flatnonzero((test|cal)&use)
                sc=model.decision_function(X[ixte])
                best={}
                for idx,val in zip(ixte,sc):
                    key=(site[idx],condition[idx])
                    if key not in best or val>best[key][0]:
                        best[key]=(val,idx)
                threshold=np.quantile([v for v,idx in best.values() if cal[idx] and condition[idx]=='uninserted'],.9,method='inverted_cdf')
                vessel_cut=np.quantile([v for v,idx in best.values() if cal[idx] and condition[idx]=='y_dark'],.9,method='inverted_cdf')
                for val,idx in best.values():
                    if test[idx]:
                        all_results.append(dict(K=k,特征=label,病例=p,位置=site[idx],条件=condition[idx],选中序位=rank[idx],分数=float(val),放行=int(val>threshold),双负对照放行=int(val>max(threshold,vessel_cut)),落对两点=int(valid[idx])))
    save('逐候选决策.csv',all_results)
    report=[]
    for k in (1,3,5):
        for label in ('中心','中心和邻层'):
            rs=[r for r in all_results if r['K']==k and r['特征']==label]
            assert len(rs)==1200
            cut=sorted(r['分数'] for r in rs if r['条件']=='uninserted')[-25]
            for name in ['患者外阈值','探索_空背景和暗Y各标定','事后固定24']:
                passed=[r for r in rs if {'患者外阈值':r['放行'],'探索_空背景和暗Y各标定':r['双负对照放行'],'事后固定24':r['分数']>cut}[name]]
                def count(t,loc=False):return sum(r['条件']==t and (not loc or r['落对两点']) for r in passed)
                report.append(dict(K=k,特征=label,阈值=name,真双灶正确=count('two',True),暗Y同位误拆=count('y_dark',True),暗Y任意双峰报警=count('y_dark'),无插入报警=count('uninserted'),单灶误报双峰=count('one'),亮Y任意双峰报警=count('y_bright')))
                if name=='事后固定24': assert count('uninserted')==24
    save('盲选一对汇总.csv',report)
    for r in report:print(*r.values())
if __name__=='__main__':main()

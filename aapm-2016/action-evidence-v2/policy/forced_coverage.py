"""Post-hoc diagnostic requiring roughly one-tenth of the 72 candidate regions in each patient to be edited.
Coverage sorting uses all unlabeled input features of that patient's simulated scenes. Ties at cutoff excluded.
"""
import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
import evaluate as e

def select_sites(pred, all_valid, which):
    usable=np.where(all_valid,pred,-np.inf)
    best=np.argmax(usable,axis=2)+1
    val=np.max(usable,axis=2)
    cutoff=np.quantile(val[which],.9,method='inverted_cdf')
    return np.where(val[which]>cutoff,best[which],0)

def main():
    with np.load(e.ROOT/'data/scenes.npz',allow_pickle=False) as f:
        cases=f['case'].astype(str);sites=f['site'].astype(str);sp=np.c_[f['sx'],f['sy']];v=f['vols'];truth=f['xy_truth']
    with np.load(e.ROOT/'render/outcomes.npz',allow_pickle=False) as f:
        scores=f['score']; xy=f['xy'];valid=f['valid'].astype(bool);prop=f['proposal'].astype(float)
    cache=e.design_features(v,prop,valid,cases,sites,sp)
    geom=(e.paired_error(xy,truth,sp)<=3.5)&(scores>-99)
    groups=np.unique(cases); rec=[]
    for i,g in enumerate(groups):
        fold=groups[i%2::2];pc=fold[(list(fold).index(g)+1)%5]
        tr=np.isin(cases,[p for p in fold if p not in (g,pc)]);cal=cases==pc;te=cases==g
        th=e.budget_threshold(scores[tr,0,0],scores[tr,2,0]); alarm=scores>th
        u=np.zeros(scores.shape)
        u[:,1]=geom[:,1].astype(float);u[:,0]=-alarm[:,0].astype(float);u[:,2]=-.5*alarm[:,2]*(1+geom[:,2].astype(float))
        diff=u[:,:,1:]-u[:,:,:1];mask=tr[:,None,None]&valid
        for state in ('center','matched','wrong','matched_model_wrong'):
            train_state='matched' if state=='matched_model_wrong' else state
            test_state='wrong' if state=='matched_model_wrong' else state
            x=cache[train_state];m=make_pipeline(StandardScaler(),Ridge(alpha=50)).fit(x[mask],diff[mask])
            z=cache[test_state]
            pr=m.predict(z.reshape(-1,z.shape[-1])).reshape(valid.shape)
            at=select_sites(pr,valid,te); ac=select_sites(pr,valid,cal)
            tt=e.take(scores[cal],ac);cut=e.budget_threshold(tt[:,0],tt[:,2])
            geo=e.take(geom[te],at);original=geom[te,:,0];testscore=e.take(scores[te],at)
            fire=testscore>cut
            rec.append(dict(case=g,policy=state,edits=int((at>0).sum()),geo_gain=int((geo[:,1]&~original[:,1]).sum()),
                            geo_loss=int((~geo[:,1]&original[:,1]).sum()),detected_nodules=int((geo[:,1]&fire[:,1]).sum()),
                            empty_alarms=int(fire[:,0].sum()),vessel_alarms=int(fire[:,2].sum()),vessel_false_pair=int((geo[:,2]&fire[:,2]).sum())))
    e.save('固定编辑比例探索_分患者.csv',rec)
    summary=[]
    for state in ('center','matched','wrong','matched_model_wrong'):
        z=[r for r in rec if r['policy']==state]
        summary.append(dict(policy=state,**{k:sum(r[k] for r in z) for k in list(z[0])[2:]}))
    e.save('固定编辑比例探索.csv',summary);print(summary)
if __name__=='__main__':main()

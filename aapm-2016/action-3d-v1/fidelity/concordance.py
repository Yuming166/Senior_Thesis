import numpy as np
from measure import save, PREV, BASE
def run():
    scenes=np.load(PREV/'data/scenes.npz')
    truth=scenes['xy_truth'];sp=np.c_[scenes['sx'],scenes['sy']];site=scenes['site'];case=scenes['case']
    def load(p):
        return np.load(p/'outcomes.npz')
    def hit(f,k,j=1):
        d=np.linalg.norm((f['xy'][:,j,k,:,None,:]-truth[:,None,:,:])*sp[:,None,None,:],axis=-1)
        e=np.minimum(np.maximum(d[:,0,0],d[:,1,1]),np.maximum(d[:,0,1],d[:,1,0]))
        return (e<=3.5)&(f['score'][:,j,k]>-99)
    by={}
    for seed,suffix in [('首轮',''),('复验','seed2')]:
        old=load(PREV/'render'/suffix)
        orig=hit(old,0)
        results={'standard':orig,'old':hit(old,1)}
        for arm in ('matched','center','wrong','twin'):
            p=BASE/'render'/arm/suffix
            if (p/'outcomes.npz').is_file():results[arm]=hit(load(p),1)
        by[seed]=results
    rows=[];cases=[]
    for seed,r in by.items():
        m=r['matched'];base=r['standard'];g=m&~base;l=~m&base
        for name,z in r.items():
            if name=='matched':continue
            rows.append(dict(seed=seed,control=name,only_matched=int((m&~z).sum()),only_control=int((~m&z).sum()),matched_gain_over_standard=int(g.sum()),also_gained_by_control=int((g&z).sum()),matched_loss_over_standard=int(l.sum()),control_rescues_this_loss=int((l&z).sum())))
        for i,s in enumerate(site):
            cases.append(dict(seed=seed,case=case[i],site=s,**{k:int(z[i]) for k,z in r.items()}))
    repeats=[]
    for arm in by['首轮'].keys()&by['复验'].keys():
        if arm=='standard':continue
        s1,s2=by['首轮'],by['复验']; g1=(s1[arm]&~s1['standard']);g2=(s2[arm]&~s2['standard']);l1=(~s1[arm]&s1['standard']);l2=(~s2[arm]&s2['standard'])
        repeats.append(dict(arm=arm,first_gain=int(g1.sum()),second_gain=int(g2.sum()),replicated_gain=int((g1&g2).sum()),first_loss=int(l1.sum()),second_loss=int(l2.sum()),replicated_loss=int((l1&l2).sum())))
    save('跨种子动作收益重叠.csv',repeats);save('同址真错邻层逐点配对.csv',cases);save('正确邻层与各对照的命中重叠.csv',rows)
    print(repeats)
if __name__=='__main__':run()

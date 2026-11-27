from pathlib import Path
import csv
import math
import numpy as np
from scipy.ndimage import gaussian_filter
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
out=Path(__file__).resolve().parent
base=out.parents[1]
bg=np.load(base/'feedback-pilot-v1/bg.npz')
grid=np.arange(65);GX,GY=np.meshgrid(grid,grid,indexing='ij')
amps=np.array([0,6,12])
def write(name,rows):
    with (out/name).open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
def generate():
    bgq=bg['q'];patients=bg['case'].astype(str);offsets=np.empty((len(patients),2),int)
    rng=np.random.default_rng(20261120);shuff=np.random.default_rng(7355)
    depth=np.exp(-.5*(np.array([-2,0,2],dtype='float32')/2.8)**2)
    for case in sorted(set(patients)):
        ids=np.flatnonzero(patients==case);sx,sy=float(bg['sx'][ids[0]]),float(bg['sy'][ids[0]])
        options=np.argwhere((np.abs((GX-32)*sx)<=6)&(np.abs((GY-32)*sy)<=6))
        offsets[ids]=options[rng.integers(len(options),size=len(ids))]
        stacks=[]
        for i in ids:
            x,y=offsets[i]
            signal=np.exp(-.5*((((GX-x)*sx)/2.8)**2+(((GY-y)*sy)/2.8)**2)).astype(np.float32)
            stacks.append(np.stack([bgq[i]-a*depth[:,None,None]*signal[None] for a in (0,6,12)]))
        perm=shuff.permutation(len(ids)); donor=np.empty(len(ids),int);donor[perm]=np.roll(perm,shuff.integers(1,len(perm)))
        choice=shuff.permutation(np.arange(len(perm))%3)
        for j,i in enumerate(ids):
            yield i,sx,sy,stacks[j],stacks[donor[j]][choice[j]],offsets[i]
def fields(vol,sx,sy):
    def filt(s,order=(0,0,0)):
        return gaussian_filter(vol,(0,s/sx,s/sy),order=order)
    small,mid,wide=filt(1.0),filt(1.7),filt(4.5)
    hxx=filt(1.7,(0,2,0))/sx**2;hxy=filt(1.7,(0,1,1))/(sx*sy);hyy=filt(1.7,(0,0,2))/sy**2
    tr=(hxx+hyy)/2;d=np.sqrt(.25*(hxx-hyy)**2+hxy**2);shape=np.clip((tr-d)/(.5+np.abs(tr+d)),-1,1)
    return [wide-mid, filt(2.5)-small, filt(7.5)-filt(2.5),shape]
def extract(vol,field,p,sx,sy):
    rr=np.hypot((GX-p[0])*sx,(GY-p[1])*sy);core=rr<=2.2;ring=(rr>=4.5)&(rr<=7)
    inner=np.median(vol[:,core],axis=1);outer=np.median(vol[:,ring],axis=1);delta=outer-inner
    sigma=np.maximum(2,1.4826*np.median(np.abs(vol[:,ring]-outer[:,None]),axis=1))
    feats=np.stack([delta,delta/sigma,*[x[:,p[0],p[1]] for x in field]],axis=1)
    close=rr<=2.5;distance=rr[close];values=field[0][:,close]
    trace=distance[np.argmax(values,axis=1)]
    n=feats[[0,2]];neighbor=np.r_[n.mean(axis=0),n.min(axis=0),feats[1,0]-np.mean(n[:,0]),
                                   feats[1,2]-np.mean(n[:,2]),trace[[0,2]].mean(),trace[[0,2]].max()]
    return feats[1], neighbor
def get_data():
    rows=[];meta=[]
    for i,sx,sy,stack,donor,truth in generate():
        other=fields(donor,sx,sy)
        for k,a in enumerate(amps):
            v=stack[k];m=fields(v,sx,sy);mask=np.hypot((GX-32)*sx,(GY-32)*sy)<=9
            p=np.argwhere(mask)[np.argmax(m[0][1][mask])]
            center,neighbor=extract(v,m,p,sx,sy)
            newmaps=[np.stack((b[0],c[1],b[2])) for c,b in zip(m,other)]
            fake_v=np.stack([donor[0],v[1],donor[2]])
            c2,n2=extract(fake_v,newmaps,p,sx,sy);assert np.allclose(c2,center)
            dist=np.hypot((p[0]-truth[0])*sx,(p[1]-truth[1])*sy)
            rows.append(dict(dog=m[0][1,p[0],p[1]],center=center,matched=np.r_[center,neighbor],wrong=np.r_[center,n2]))
            meta.append(dict(case=str(bg['case'][i]),site=str(bg['site'][i]),amp=int(a),dist_mm=round(dist,5),x=int(p[0]),y=int(p[1])))
    return rows,meta
def run():
    rows,meta=get_data();cases=np.array([x['case'] for x in meta]);amp=np.array([x['amp'] for x in meta]);loc=np.array([x['dist_mm']<=4 for x in meta])
    label=(amp>0)&loc;patients=sorted(set(cases));per=[];raw=[];summary=[]
    for arm in ['dog','center','matched','wrong']:
        X=np.stack([r[arm] for r in rows]);oof=np.zeros(len(rows))
        for fi,case in enumerate(patients):
            test=cases==case;cal=np.isin(cases,[patients[(fi+1)%10],patients[(fi+2)%10]])
            train=~(test|cal);unins=cal&(amp==0)
            if arm=='dog':score=X[test];bg_score=X[unins]
            else:
                model=make_pipeline(StandardScaler(),LogisticRegression(C=.2,class_weight='balanced',max_iter=600))
                model.fit(X[train],label[train]);score=model.predict_proba(X[test])[:,1];bg_score=model.predict_proba(X[unins])[:,1]
            cutoff=sorted(bg_score)[math.ceil(.9*len(bg_score))-1];oof[test]=score;keep=score>cutoff
            s=dict(arm=arm,case=case,threshold=cutoff,background=int(sum(keep & (amp[test]==0))))
            for a in (6,12):
                included=np.isin(amp[test],[0,a]);s['auc'+str(a)]=roc_auc_score(amp[test][included]==a,score[included])
                s['any'+str(a)]=int(sum(keep&(amp[test]==a)));s['located'+str(a)]=int(sum(keep&(amp[test]==a)&loc[test]))
            per.append(s)
            for j,pr,yes in zip(np.flatnonzero(test),score,keep):
                raw.append(dict(meta[j],arm=arm,score=float(pr),accepted=int(yes)))
        cutoff=sorted(oof[amp==0])[-25];admit=oof>cutoff;assert sum(admit&(amp==0))==24
        for s in per:
            if s['arm']!=arm:continue
            for a in [6,12]:
                s['exact24_located'+str(a)]=int(sum(admit&loc&(amp==a)&(cases==s['case'])))
        ss=[x for x in per if x['arm']==arm]
        record={k:(arm if k=='arm' else np.mean([x[k] for x in ss]) if k.startswith('auc') else sum(x[k] for x in ss)) for k in ss[0] if k not in ['case','threshold']}
        summary.append(record)
    write('单灶特征汇总.csv',summary);write('逐病例.csv',per);write('逐候选.csv',raw)
    print('all candidates within 4mm',[(a,int(sum(loc&(amp==a)))) for a in [6,12]])
    rng=np.random.default_rng(32719);bi=rng.integers(0,10,(5000,10));comparisons=[]
    for a,b in [('matched','center'),('matched','wrong'),('matched','dog'),('center','dog')]:
        left=[x for x in per if x['arm']==a];right=[x for x in per if x['arm']==b]
        for key in ['auc6','auc12','located6','located12','background','exact24_located6','exact24_located12']:
            d=np.array([x[key]-y[key] for x,y in zip(left,right)]);lo,hi=np.quantile(d[bi].mean(1),[.025,.975]);comparisons.append(dict(comparison=a+'-'+b,metric=key,mean_patient_difference=d.mean(),lower=lo,upper=hi))
    write('患者配对差.csv',comparisons)
if __name__=='__main__':run()

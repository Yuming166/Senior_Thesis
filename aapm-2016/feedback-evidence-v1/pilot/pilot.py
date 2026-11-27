from pathlib import Path
import csv
import math
import sys
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score

out = Path(__file__).resolve().parent
legacy = out.parents[1]/'feedback-study-v2/topology'
sys.path.insert(0,str(legacy))
from topology import bg, types, ix, iy, synthsignals, judge

def read(path):
    with path.open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))

def write(name, data):
    with (out/name).open('w', encoding='utf-8-sig', newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(data[0]))
        w.writeheader()
        w.writerows(data)

def maps(vol, spacing):
    def gf(s, order=(0,0,0)):
        return gaussian_filter(vol,(0, s/spacing[0], s/spacing[1]),order=order)
    inner = gf(1.5)
    residual = vol-inner
    # Positive response means darker than the local background.
    return [
        gf(4.5)-inner,
        np.sqrt(np.maximum(4,gaussian_filter(residual**2,(0,4.5/spacing[0],4.5/spacing[1])))),
        gf(1.5,(0,2,0))/spacing[0]**2,
        gf(1.5,(0,1,1))/(spacing[0]*spacing[1]),
        gf(1.5,(0,0,2))/spacing[1]**2,
    ]

def features(m, p, q, spacing):
    delta=(q-p)*spacing
    length=np.linalg.norm(delta)
    u=delta/max(length,1e-6)
    v=np.array([-u[1],u[0]])
    mid=(p+q)/2
    # Sample relative to the two predicted peaks, in mm. Symmetric across endpoint order and z.
    locations=[(t,lateral) for t,lateral in [
        (-1,0),(1,0),(-.5,0),(.5,0),(0,0),(0,-3),(0,3),(-.5,-3),(-.5,3),(.5,-3),(.5,3)]]
    pts=np.array([mid+(u*t*length/2+v*y)/spacing for t,y in locations])
    select=lambda x: np.stack([map_coordinates(a,pts.T,order=1,mode='nearest') for a in x])
    val,noise,hxx,hxy,hyy=map(select,m)
    ev_gap=np.sqrt(.25*(hxx-hyy)**2+hxy**2)
    small=(hxx+hyy)/2-ev_gap
    large=(hxx+hyy)/2+ev_gap
    roundness=np.clip(small/(np.abs(large)+.5),-1,1)
    ends=val[:,:2]
    weak=ends.min(axis=1)
    mean=ends.mean(axis=1)
    balance=np.abs(ends[:,0]-ends[:,1])
    snr=(ends/noise[:,:2]).min(axis=1)
    round_min=roundness[:,:2].min(axis=1)
    bridge=val[:,4]-val[:,5:7].mean(axis=1)
    inner=val[:,2:4].mean(axis=1)-val[:,7:11].mean(axis=1)
    drift=val[:,2:4].mean(axis=1)-mean
    # Cross-sectional curvature along and normal to proposed bridge at midpoint.
    normal=v[0]**2*hxx[:,4]+2*v[0]*v[1]*hxy[:,4]+v[1]**2*hyy[:,4]
    parallel=u[0]**2*hxx[:,4]+2*u[0]*u[1]*hxy[:,4]+u[1]**2*hyy[:,4]
    ridge=normal-parallel
    center=[length,weak[1],mean[1],balance[1],snr[1],round_min[1],bridge[1],inner[1],drift[1],ridge[1]]
    n=np.array([0,2])
    neighbor=[weak[n].max(),weak[n].min(),np.mean(mean[n]),np.max(balance[n]),snr[n].max(),np.mean(round_min[n]),
              bridge[n].max(),bridge[n].min(),inner[n].max(),drift[n].max(),drift[n].min(),ridge[n].max()]
    cross=[mean[1]-np.mean(mean[n]),abs(weak[1]-np.max(weak[n])),max(bridge[n])-bridge[1],max(drift[n])-drift[1],round_min[1]-np.mean(round_min[n])]
    return np.array(center),np.array(neighbor),np.array(cross)

def prepare():
    prior={(x['site'],x['scenario']):x for x in read(legacy/'all-pair-locations.csv') if x['strategy']=='raw'}
    raw=bg['q']; site=bg['site']; patients=bg['case']; dataset=[]
    rs=np.random.default_rng(7821)
    for ca in sorted(set(patients)):
        ids=np.flatnonzero(patients==ca)
        donor_index=np.roll(rs.permutation(len(ids)),1)
        # A random cyclic shift by nonzero index of a random site order is a derangement.
        perm=rs.permutation(len(ids))
        donor_index=np.empty(len(ids),dtype=int)
        donor_index[perm]=np.roll(perm,int(rs.integers(1,len(ids))))
        donor_type=rs.permutation(np.arange(len(ids))%len(types))
        assert np.all(donor_index!=np.arange(len(ids)))
        volumes=[]
        for j,i in enumerate(ids):
            spacing=np.array([bg['sx'][i],bg['sy'][i]])
            signals,_,_,_=synthsignals(str(site[i]),*spacing,j)
            volumes.append(np.asarray(raw[i][None]+signals,np.float32))
        for j,i in enumerate(ids):
            spacing=np.array([bg['sx'][i],bg['sy'][i]])
            site_id=str(site[i]); stack=volumes[j]
            mask=np.hypot(ix*spacing[0],iy*spacing[1])<=12
            _,pp,qq=judge(stack[:,1],*spacing,mask)
            mis=volumes[donor_index[j]][donor_type[j]]; mis_maps=maps(mis,spacing)
            for k,t in enumerate(types):
                p,q=pp[k],qq[k];ref=prior[site_id,t]
                assert tuple([*p,*q])==tuple(int(ref[g]) for g in ['p1x','p1y','p2x','p2y'])
                real_maps=maps(stack[k],spacing)
                c,n,interaction=features(real_maps,p,q,spacing)
                corrupted=[np.stack((v[0],a[1],v[2])) for a,v in zip(real_maps,mis_maps)]
                c2,n2,int2=features(corrupted,p,q,spacing)
                assert np.allclose(c,c2)
                dataset.append((str(ca),site_id,t,int(ref['found']),dict(center=c,neighbor=n,
                    matched=np.r_[c,n,interaction],wrong=np.r_[c,n2,int2])))
    return dataset

def evaluate(data, arms=('center','neighbor','matched','wrong'), contrasts=(('matched','center'),('matched','wrong'),('neighbor','center')), prefix=''):
    rng=np.random.default_rng(32719)
    cases=np.array([x[0] for x in data]);sites=np.array([x[1] for x in data])
    kind=np.array([x[2] for x in data]);located=np.array([x[3] for x in data]).astype(bool)
    patients=sorted(set(cases)); patient_stats=[]; all_rows=[]
    bs=rng.integers(0,10,size=(5000,10))
    for arm in arms:
        X=np.stack([x[-1][arm] for x in data]);outp=np.zeros(len(X))
        for fi,ca in enumerate(patients):
            calibration=[patients[(fi+1)%10],patients[(fi+2)%10]]
            test=cases==ca;cal=np.isin(cases,calibration);fit=(~test)&(~cal)&np.isin(kind,['two','y_dark'])
            model=make_pipeline(StandardScaler(),LogisticRegression(C=.2,max_iter=600))
            model.fit(X[fit],kind[fit]=='two')
            ps=model.predict_proba(X[test])[:,1];outp[test]=ps
            calibr=model.predict_proba(X[cal&(kind=='uninserted')])[:,1]
            assert len(calibr)==48
            cutoff=sorted(calibr)[math.ceil(.9*len(calibr))-1]
            sub=kind[test];le=located[test];tt=ps[sub=='two'];yy=ps[sub=='y_dark']
            roc=roc_auc_score(np.r_[np.ones(24),np.zeros(24)],np.r_[tt,yy])
            s=dict(arm=arm,case=ca,calibrators='|'.join(calibration),cutoff=cutoff,auc=roc,site_order=np.mean((tt>yy)+.5*(tt==yy)))
            for t in types:
                a=(ps>cutoff)&(sub==t)
                s[t+'_alarm']=int(sum(a));s[t+'_localized']=int(sum(a&le))
            patient_stats.append(s)
            for site,t,f,pr in zip(sites[test],sub,le,ps):
                all_rows.append(dict(arm=arm,case=ca,site=site,condition=t,localized=int(f),probability=pr,accepted=int(pr>cutoff)))
        cutoff=sorted(outp[kind=='uninserted'])[-25]
        keep=outp>cutoff
        assert np.sum(keep&(kind=='uninserted'))==24
        for z in patient_stats:
            if z['arm']!=arm: continue
            sel=cases==z['case']
            for t in ['two','y_dark']:
                z[t+'_exact24_localized']=sum(sel&keep&(kind==t)&located)
    write(prefix+'留一病例.csv',patient_stats);write(prefix+'盲位置逐建议.csv',all_rows)
    summary=[];diff=[]
    for arm in arms:
        ss=[x for x in patient_stats if x['arm']==arm]
        record=dict(arm=arm)
        for key in ss[0]:
            if key in ['arm','case','calibrators','cutoff']: continue
            vs=[x[key] for x in ss]
            record[key]=(np.mean(vs) if key in ['auc','site_order'] else np.sum(vs))
        summary.append(record)
    for left,right in contrasts:
        l=[x for x in patient_stats if x['arm']==left];r=[x for x in patient_stats if x['arm']==right]
        for k in ['auc','site_order','two_localized','y_dark_localized','uninserted_alarm','two_exact24_localized','y_dark_exact24_localized']:
            d=np.array([a[k]-b[k] for a,b in zip(l,r)]);boot=d[bs].mean(1)
            diff.append(dict(comparison=left+'-'+right,metric=k,mean_patient_difference=d.mean(),
                             bootstrap_low=np.quantile(boot,.025),bootstrap_high=np.quantile(boot,.975)))
    write(prefix+'特征组对照.csv',summary);write(prefix+'病例配对区间.csv',diff)
    print(*summary,sep='\n')
if __name__=='__main__':
    evaluate(prepare())

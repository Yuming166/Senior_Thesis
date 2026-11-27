"""Paired, fixed-rank geometric and burden-matched assessment on two seed rounds."""
from pathlib import Path
import csv
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
PREVIOUS=ROOT.parent/'action-evidence-v2'
NAMES=['standard','old','matched','wrong','center']
RULES=['common','separate','cohort','repeat_common','repeat_separate','repeat_cohort']
SAMPLES=10000

def read_csv(p):
    with p.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))

def write_csv(name,rows):
    with (HERE/name).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def match(xy,truth,spacing):
    d=np.linalg.norm((xy[...,None,:]-truth[:,None,None,None,:,:])*spacing[:,None,None,None,None,:],axis=-1)
    return np.minimum(np.maximum(d[...,0,0],d[...,1,1]),np.maximum(d[...,0,1],d[...,1,0]))

def load(seed, names, sites, cohort, truth, spacing):
    folder=Path('.') if seed==1 else Path('seed2')
    files={arm:ROOT/'render'/arm/folder/'outcomes.npz' for arm in names if arm not in ('old','standard')}
    result={}
    ref=np.load(PREVIOUS/'render'/folder/'outcomes.npz')
    for arm in names:
        z=np.load(files[arm]) if arm in files else ref
        for k in ['site','case','conditions','proposal','valid']:
            np.testing.assert_array_equal(z[k],ref[k])
        np.testing.assert_array_equal(z['site'],sites)
        np.testing.assert_array_equal(z['case'],cohort)
        np.testing.assert_array_equal(z['conditions'],['empty','nodules','vessel'])
        np.testing.assert_array_equal(z['xy'][:,:,0],ref['xy'][:,:,0])
        np.testing.assert_allclose(z['score'][:,:,0],ref['score'][:,:,0],rtol=0,atol=.002)
        coords=z['xy']
        err=match(coords,truth,spacing)
        score=z['score'];valid=np.concatenate([np.ones(score.shape[:2]+(1,),bool),z['valid']],axis=-1)
        assert valid.all() and np.isfinite(score).all()
        good=(score>-99) & (err<=3.5) & valid
        result[arm]=(score,good,err)
    return result

def cutoff(scores, mask):
    return max(np.quantile(scores[mask,t],.90,method='inverted_cdf') for t in (0,2))

def main(names=NAMES, seed_order=(1,2)):
    with np.load(PREVIOUS/'data/scenes.npz') as scene:
        sites,case,truth=scene['site'],scene['case'],scene['xy_truth']
        spacing=np.c_[scene['sx'],scene['sy']]
    source=read_csv(PREVIOUS/'policy/folds.csv')
    cal={z['test_case']:z['calibration_case'] for z in source if z['policy']=='standard'}
    assert len(cal)==10 and all(sum(case==c)==24 for c in cal)
    armset = {}
    for s in seed_order:
        suffix=Path('.') if s==1 else Path('seed2')
        twin_file=ROOT/'render/twin'/suffix/'outcomes.npz'
        armset[s]=names+(['twin'] if twin_file.exists() and 'matched' in names else [])
    seeds={s:load(s,armset[s],sites,case,truth,spacing) for s in seed_order}
    patients=[];details=[];ceilings=[]
    for seed,data in seeds.items():
        for arm in data:
            if arm=='standard':continue
            score,good,_=data[arm]
            g=good[:,1]; baseline=g[:,0]; any_good=g.any(axis=1)
            ceilings.append(dict(seed=seed,arm=arm,standard=int(baseline.sum()),oracle=int(any_good.sum()),
                                 reducible_misses=int((~baseline&any_good).sum()),potentially_lost=int((baseline&(~g[:,1:]).any(axis=1)).sum())))
        for arm in data:
            sb,gb,eb=data['standard']
            for rank in ([0] if arm=='standard' else [1,2,3]):
                sc,go,er=data[arm]
                for rule in (RULES[:3] if seed==1 else RULES):
                    calibration=seeds[seed if rule.startswith('repeat_') else 1]
                    basecal=calibration['standard'][0][:,:,0]
                    armcal=calibration[arm][0][:,:,rank]
                    for p,pc in cal.items():
                        sel=case==p
                        learn=np.ones(len(case),bool) if rule.endswith('cohort') else case==pc
                        cutb=cutoff(basecal,learn)
                        cuta=cutb if rule.endswith('common') else cutoff(armcal,learn)
                        bs=sb[sel,:,0]>cutb
                        sr=sc[sel,:,rank];gs=go[sel,:,rank]; st=gb[sel,:,0]
                        act=sr>cuta
                        g0,g1=st[:,1],gs[:,1]; h0=bs[:,1]&g0;h1=act[:,1]&g1
                        metrics=dict(geo_hits=int(g1.sum()),corrected=int((~g0&g1).sum()),displaced=int((g0&~g1).sum()),
                                     net_geo=int(g1.sum())-int(g0.sum()),detected=int(h1.sum()),detected_gains=int((h1&~h0).sum()),
                                     detected_losses=int((~h1&h0).sum()),score_gains_without_geom=int((h1&~h0&g0).sum()),
                                     score_losses_without_geom=int((~h1&h0&g1).sum()),empty_alarms=int(act[:,0].sum()),
                                     vessel_alarms=int(act[:,2].sum()),vessel_branch_false=int((act[:,2]&gs[:,2]).sum()))
                        patients.append(dict(seed=seed,arm=arm,rank=rank,rule=rule,case=p,cutoff=cuta,**metrics))
                        if rank>1 or rule!='separate':continue
                        ids=np.flatnonzero(sel)
                        for kk,i in enumerate(ids):
                            for j,t in enumerate(['empty','nodules','vessel']):
                                details.append(dict(seed=seed,arm=arm,case=p,site=sites[i],condition=t,rank=rank,err_mm=round(er[i,j,rank],4),
                                              geometry=int(gs[kk,j]),score=float(sr[kk,j]),cutoff=cuta,alarm=int(act[kk,j]),
                                              standard_geometry=int(st[kk,j]),standard_alarm=int(bs[kk,j]),standard_cutoff=cutb))
    write_csv('分患者与阈值.csv',patients);write_csv('首候选逐场景.csv',details);write_csv('动作空间上界.csv',ceilings)
    metrics=list(metrics)
    index={(row['seed'],row['arm'],row['rank'],row['rule'],row['case']): row for row in patients}
    summ=[]
    for seed,arm,rank,rule in dict.fromkeys((r['seed'],r['arm'],r['rank'],r['rule']) for r in patients):
        v=[index[seed,arm,rank,rule,c] for c in cal]
        sums={m:sum(q[m] for q in v) for m in metrics}
        assert sums['net_geo']==sums['corrected']-sums['displaced']
        if rule in ['cohort','repeat_cohort'] and (seed==1 or rule.startswith('repeat')):
            assert sums['empty_alarms']<=24 and sums['vessel_alarms']<=24
        summ.append(dict(seed=seed,arm=arm,rank=rank,rule=rule,**sums))
    write_csv('汇总.csv',summ)
    rng=np.random.default_rng(20261120);sample=rng.integers(0,len(cal),(SAMPLES,len(cal)))
    comp=[]
    for seed in seed_order:
        for rule in ('common','separate','cohort'):
            for base in [x for x in armset[seed] if x!='matched'] if 'matched' in names else []:
                for m in ['net_geo','detected','empty_alarms','vessel_alarms','vessel_branch_false']:
                    dif=np.array([index[seed,'matched',1,rule,c][m]-index[seed,base,int(base!='standard'),rule,c][m] for c in cal])
                    mean=dif.mean();lo,hi=np.quantile(dif[sample].mean(axis=1),[.025,.975])
                    comp.append(dict(seed=seed,rule=rule,baseline=base,metric=m,total_diff=int(dif.sum()),mean_per_patient=round(mean,3),
                                     lower=round(lo,3),upper=round(hi,3),patients_improved=int((dif>0).sum()),patients_worse=int((dif<0).sum())))
    if comp:write_csv('患者配对区间.csv',comp)
    for r in summ:
        if r['rule']=='separate' and r['rank']<=1: print(r)
    return patients,summ
if __name__=='__main__':main()

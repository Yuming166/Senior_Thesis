"""Audit coverage of lists and per-crop alarm decisions using fixed matching rules."""
from collections import defaultdict
import csv
import hashlib
from pathlib import Path
import sys
import numpy as np

OUT = Path(__file__).resolve().parent
RUN = OUT.parent
BASE = RUN.parent
sys.path.insert(0, str(BASE/'matched'))
from compare import aligned, apply_rule, metrics, save

MODES = ('uncoupled','joint')
SEEDS = ('primary','repeat')
SCENES = ('empty','nodules','vessel')


def refs():
    with np.load(BASE/'data/input.npz') as f, np.load(BASE/'data/reference.npz') as g:
        sites = [str(v) for v in f['site']]
        assert list(g['site']) == sites and len(sites) == len(set(sites)) == 240
        return sites, f['case'], np.stack([f['sx'], f['sy']], axis=-1), g['xy_truth']


def check_proposals():
    ids,cases,spacing,true = refs()
    rows=[]
    for seed in SEEDS:
        for mode in MODES:
            with np.load(RUN/'proposals'/f'{seed}_{mode}.npz') as f:
                assert list(f['sites']) == ids
                xy=f['coords']
                dx=(xy[:,:,:,:,None,:]-true[:,None,None,None,:,:])*spacing[:,None,None,None,None,:]
                d=np.linalg.norm(dx,axis=-1)
                best=np.minimum(np.maximum(d[...,0,0],d[...,1,1]),np.maximum(d[...,1,0],d[...,0,1]))
                hit=(best<=3.5)&f['valid'].astype(bool)
                for k in (1,3,5,10):
                    covered = hit[:,:,:k].any(axis=2)
                    for case in [*np.unique(cases),'ALL']:
                        ix=cases==case if case!='ALL' else np.ones(len(cases),bool)
                        rows.append(dict(seed=seed,mode=mode,case=case,K=k,n=int(ix.sum()),
                                    double=int(covered[ix,1].sum()),empty_at_pseudo_xy=int(covered[ix,0].sum()),
                                    vessel_ends=int(covered[ix,2].sum())))
    save(OUT/'候选覆盖及空背景对照.csv',rows)


def evaluate():
    with (RUN/'rerank/逐场景重排.csv').open(encoding='utf-8-sig') as f:
        raw=list(csv.DictReader(f))
    ids,patients,spacing,true=refs()
    indices={s:i for i,s in enumerate(ids)}
    data=defaultdict(lambda:defaultdict(dict))
    for row in raw:
        seed,mode=row['seed'],row['mode']
        if seed not in SEEDS or mode not in MODES: continue
        key=seed,mode,row['learner'],int(row['K'])
        s,c=row['site'],row['case']
        i=indices[s]
        assert c==patients[i]
        coords=np.array([[int(row['x1']),int(row['y1'])],[int(row['x2']),int(row['y2'])]])
        distances=np.linalg.norm((coords[:,None]-true[i])*spacing[i],axis=-1)
        close= min(max(distances[0,0],distances[1,1]),max(distances[1,0],distances[0,1]))<=3.5
        assert bool(int(row['localized'])) == (bool(close) and (coords>=0).all())
        assert row['scenario'] not in data[key][c,s]
        data[key][c,s][row['scenario']]=row
    sites=sorted(zip(patients,ids))
    cases=np.array([c for c,_ in sites]); pats=np.unique(cases)
    ties=np.array([hashlib.sha256(f'aapm5/{c}/{s}'.encode()).hexdigest() for c,s in sites])
    results={}; summary=[]; case_summary=[]
    for key,entries in data.items():
        seed,mode,learner,k=key
        assert sorted(entries)==sites
        scores,geo,cut=aligned(entries,sites)
        for rule in ('case_2','held_cal','case_1','case_3','pooled_24'):
            alarm=apply_rule(rule,scores,cases,cut,ties)
            met=metrics(alarm,geo)
            results[key+(rule,)]=met
            base=dict(seed=seed,mode=mode,learner=learner,K=k,rule=rule)
            summary.append(dict(**base,**{m:int(v.sum()) for m,v in met.items()}))
            for p in pats:
                mask=cases==p
                case_summary.append(dict(**base,case=p,**{m:int(v[mask].sum()) for m,v in met.items()}))
    with (BASE/'matched/等误报汇总.csv').open(encoding='utf-8-sig') as f:
        old=[r for r in csv.DictReader(f) if r['reader']=='volume' and r['mode'] in MODES]
    for r in old:
        base=results[r['seed'],r['mode'],'frozen',1,r['rule']]
        assert all(int(r[m])==v.sum() for m,v in base.items())
    boot=np.random.default_rng(28114).integers(0,10,(10000,10))
    compares=[]
    for seed in SEEDS:
        comparisons=[
            (f'{mode}_reader_upgrade',(mode,'rerank',5),(mode,'frozen',1)) for mode in MODES
        ] + [
            ('generator_with_new',('joint','rerank',5),('uncoupled','rerank',5)),
            ('generator_with_old',('joint','frozen',1),('uncoupled','frozen',1))
        ]
        for title,lkey,rkey in comparisons:
            for rule in ('case_2','held_cal'):
                left=results[(seed,)+lkey+(rule,)];right=results[(seed,)+rkey+(rule,)]
                for m in left:
                    gain=left[m]&~right[m]; loss=right[m]&~left[m]
                    delta=left[m].astype(float)-right[m]
                    diff=np.array([delta[cases==c].mean()*100 for c in pats])
                    lo,hi=np.quantile(diff[boot].mean(axis=1),[.025,.975])
                    compares.append(dict(seed=seed,contrast=title,rule=rule,metric=m,
                         before=int(right[m].sum()),after=int(left[m].sum()),gains=int(gain.sum()),
                         losses=int(loss.sum()),delta_pp=round(diff.mean(),3),
                         low_pp=round(lo,3),high_pp=round(hi,3)))
    save(OUT/'不同候选数与误报水平.csv',summary)
    save(OUT/'逐病例工作点.csv',case_summary)
    save(OUT/'主要配对比较.csv',compares)


if __name__=='__main__':
    if '--coverage' in sys.argv: check_proposals()
    else: evaluate()

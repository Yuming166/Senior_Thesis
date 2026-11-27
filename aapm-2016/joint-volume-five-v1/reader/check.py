"""Audit registration and score discrimination on paired simulated conditions."""
from collections import defaultdict
import csv
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score
from score import HERE, RUNS, READERS, save_csv

def read(name):
    with (HERE/name).open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))

def main():
    aud=read('独立阈值与训练记录.csv')
    assert all(int(r['cal_empty_alarms'])==2 for r in aud)
    g=defaultdict(list)
    for a in read('逐场景盲搜.csv'):
        g[a['reader'],a['seed'],a['mode'],a['case']].append(a)
    summ=[]
    for reader in READERS:
        for seed,mode in RUNS:
            keys=[k for k in g if k[:3]==(reader,seed,mode)]
            auc=[]; orders=[];geom=0; both=0; empty=0; vessel=0
            for k in keys:
                assert len(g[k])==72
                vals={}
                for i in g[k]:
                    ty=i['scenario']
                    vals.setdefault(ty,{})[i['site']]=float(i['score'])
                    loc=int(i['localized']);a=int(i['cal_alarm'])
                    if ty=='nodules':
                        geom+=loc; both+=loc*a
                    elif ty=='empty':empty+=a
                    elif ty=='vessel':vessel+=a*loc
                a,b=(np.array([vals[ty][s] for s in sorted(vals[ty])]) for ty in ('nodules','vessel'))
                auc.append(roc_auc_score(np.repeat([1,0],24),np.r_[a,b]))
                orders.append(np.mean((a>b)+.5*(a==b)))
            assert len(auc)==10
            summ.append(dict(reader=reader,seed=seed,mode=mode,geometric=geom,
                       fixed_cal_correct=both,fixed_cal_empty=empty,fixed_cal_vessel_split=vessel,
                       macro_nodule_vessel_auc=np.mean(auc),matched_score_order=np.mean(orders)))
    save_csv('五层观察者核对.csv',summ)
    for r in summ:
        print(r['reader'],r['seed'],r['mode'],r['geometric'],r['fixed_cal_correct'],r['fixed_cal_empty'],round(r['macro_nodule_vessel_auc'],4),round(r['matched_score_order'],4))

if __name__=='__main__':
    main()

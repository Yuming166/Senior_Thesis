"""Cross-fit a frozen observer, score all modes, then audit location using held-out truth."""
import csv
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from read_five import BASE, HERE, READERS, output_path

SCENARIOS = ('empty', 'nodules', 'vessel')
RUNS = [(seed, mode) for seed in ('primary','repeat') for mode in ('standard','uncoupled','joint')]
RUNS += [('fixed','raw'), ('fixed','template')]

def save_csv(name, rows):
    path = HERE/name
    tmp = path.with_suffix('.partial.csv')
    with tmp.open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)

def load(seed, mode, truth, spacing, sites):
    with np.load(output_path(seed, mode)) as f:
        assert np.array_equal(f['sites'],sites)
        coords=f['coords']
        # Pair endpoints in either order; choose the matching with smallest worst distance.
        d=np.linalg.norm((coords[...,None,:]-truth[:,None,None,None,:,:])*spacing[:,None,None,None,None,:],axis=-1)
        forward_worst = np.maximum(d[...,0,0],d[...,1,1])
        backward_worst = np.maximum(d[...,0,1],d[...,1,0])
        err=np.minimum(forward_worst,backward_worst)
        valid=(coords[...,0,0]>=0)&(coords[...,1,0]>=0)
        return {reader: dict(x=f[reader], xy=coords[:,:,j], valid=valid[:,:,j],
                       geo=(err[:,:,j]<=3.5)&valid[:,:,j], error=err[:,:,j])
                for j,reader in enumerate(READERS)}

def apply(model,item,mask):
    shape=item['valid'][mask].shape
    if model is None:
        result=np.zeros(shape)
    else:
        x=item['x'][mask].reshape(np.prod(shape),-1)
        result=model.decision_function(x).reshape(shape)
    result[~item['valid'][mask]]=-1e6
    return result

def main():
    with np.load(BASE/'data/input.npz') as f:
        cases=f['case']; sites=f['site']; spacing=np.c_[f['sx'],f['sy']]
    with np.load(BASE/'data/reference.npz') as f:
        assert np.array_equal(f['site'],sites)
        truth=f['xy_truth']
    assert len(set(sites)) == 240 and len(set(cases)) == 10 and truth.shape==(240,2,2)
    fold_file=BASE.parent/'action-evidence-v2/policy/folds.csv'
    with fold_file.open(encoding='utf-8-sig') as f:
        folds={row['test_case']:row for row in csv.DictReader(f) if row['policy']=='standard'}
    obs={run:load(*run,truth,spacing,sites) for run in RUNS}
    detailed=[]; audit=[]
    for patient in sorted(set(cases)):
        fold=folds[patient]
        test=cases==patient
        cal=cases==fold['calibration_case']
        train=np.isin(cases,fold['training_cases'].split('|'))
        assert train.sum()==72 and cal.sum()==test.sum()==24
        assert not ((test&train)|(cal&train)|(test&cal)).any()
        for reader in READERS:
            std=obs['primary','standard'][reader]
            y=(std['geo'][train] & np.array([False,True,False])).ravel()
            model=None
            if len(np.unique(y))==2:
                model=make_pipeline(StandardScaler(),LogisticRegression(C=.2,class_weight='balanced',max_iter=600))
                model.fit(std['x'][train].reshape(len(y),-1),y)
            for seed,mode in RUNS:
                item=obs[seed,mode][reader]
                calibration_seed='fixed' if seed=='fixed' else 'primary'
                # Use the standard clinical-background calibration for the noiseless diagnostic only.
                calibrator=obs['primary','standard'][reader] if mode=='template' else obs[calibration_seed,mode][reader]
                empty=apply(model,calibrator,cal)[:,0]
                ranking=np.sort(empty)[::-1]
                cut=(ranking[1]+ranking[2])/2
                n_cal=int((empty>cut).sum())
                score=apply(model,item,test)
                audit.append(dict(seed=seed,mode=mode,reader=reader,case=patient,
                    training_cases=fold['training_cases'],calibration_case=fold['calibration_case'],
                    train_positives=int(y.sum()),calibration_empty_supplied=len(empty),
                    empty_cal_cut=float(cut),cal_empty_alarms=n_cal))
                for j,i in enumerate(np.flatnonzero(test)):
                    for t,scenario in enumerate(SCENARIOS):
                        valid=item['valid'][i,t]
                        xy=item['xy'][i,t].reshape(-1)
                        detailed.append(dict(seed=seed,mode=mode,reader=reader,case=patient,site=sites[i],
                           scenario=scenario,score=score[j,t],localized=int(item['geo'][i,t]),
                           max_match_error_mm=float(item['error'][i,t]) if valid else '',
                           x1=int(xy[0]),y1=int(xy[1]),x2=int(xy[2]),y2=int(xy[3]),
                           empty_cal_cut=float(cut),cal_alarm=int(score[j,t]>cut)))
    assert len(detailed)==720*len(READERS)*len(RUNS)
    assert len({(r['seed'],r['mode'],r['reader'],r['site'],r['scenario']) for r in detailed})==len(detailed)
    assert all(np.isfinite([r['score'],r['empty_cal_cut']]).all() for r in detailed)
    save_csv('独立阈值与训练记录.csv',audit)
    save_csv('逐场景盲搜.csv',detailed)
    print('完成证据独立五层阅读',len(detailed),'行',flush=True)

if __name__=='__main__':
    main()

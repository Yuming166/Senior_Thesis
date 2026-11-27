"""Audit the already committed candidate bank using simulated nodule coordinates."""
from collections import defaultdict
from pathlib import Path
import csv

import numpy as np

from collect import HERE, ROOT, RUNS, peak_pairs


def write(name, rows):
    with (HERE/name).open('w', encoding='utf-8-sig',newline='') as stream:
        writer = csv.DictWriter(stream,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def aligned_pair(pairs, hit):
    lo,hi = pairs.T
    return (hit[lo,0]&hit[hi,1]) | (hit[lo,1]&hit[hi,0])


def inspect(seed,mode,sites,cases,spacing,truth):
    stem=f'{seed}_{mode}'
    with np.load(HERE/(stem+'_peaks.npz')) as file:
        support=file['peaks'][:,1]
    with np.load(HERE/(stem+'.npz')) as file:
        np.testing.assert_array_equal(sites,file['sites'])
        xy=file['coords'][:,1]
        valid=file['valid'][:,1]
    rec=[]
    for i in range(len(sites)):
        m=support[i]
        peaks=np.argwhere(m>0)
        values=m[tuple(peaks.T)]
        hit=np.linalg.norm((peaks[:,None,:]-truth[i])*spacing[i],axis=-1)<=3.5
        hits=hit.any(axis=0)
        all_unfiltered=np.stack(np.triu_indices(len(peaks),k=1),axis=1)
        distinct=bool(aligned_pair(all_unfiltered,hit).any())
        eligible,_=peak_pairs(peaks,values,spacing[i])
        correct=np.flatnonzero(aligned_pair(eligible,hit))
        rank=int(correct[0]+1) if correct.size else 0
        # Independent per-rank Cartesian distance matching from saved coordinates.
        d=np.linalg.norm((xy[i,:,:,None,:]-truth[i][None,None,:,:])*spacing[i],axis=-1)
        worst=np.minimum(np.maximum(d[:,0,0],d[:,1,1]),np.maximum(d[:,1,0],d[:,0,1]))
        true_saved=valid[i] & (worst<=3.5)
        geo_rank=np.flatnonzero(true_saved)
        assert np.array_equal(peaks[eligible[:10]],xy[i,valid[i]])
        assert (int(geo_rank[0]+1) if geo_rank.size else 0) == (rank if 1<=rank<=10 else 0)
        rec.append(dict(seed=seed,mode=mode,case=cases[i],site=sites[i],
            n_peaks=len(peaks),n_pairs=len(eligible),peak_a=int(hits[0]),peak_b=int(hits[1]),
            any_peak=int(hits.any()),both_peak=int(hits.all()),distinct=int(distinct),
            all_eligible=int(rank>0),top1=int(rank==1),top3=int(0<rank<=3),top5=int(0<rank<=5),
            top10=int(0<rank<=10),rank_first=rank))
    return rec


def summarize(values):
    counts={key:sum(int(r[key]) for r in values)
            for key in ('peak_a','peak_b','any_peak','both_peak','distinct','all_eligible','top1','top3','top5','top10')}
    return dict(n=len(values),**counts,miss_no_peak=len(values)-counts['any_peak'],
                miss_only_one_endpoint=counts['any_peak']-counts['both_peak'],
                miss_reuses_peak=counts['both_peak']-counts['distinct'],
                miss_separation=counts['distinct']-counts['all_eligible'],
                miss_depth10=counts['all_eligible']-counts['top10'],
                median_peaks=float(np.median([r['n_peaks'] for r in values])),
                median_pairs=float(np.median([r['n_pairs'] for r in values])))


def main():
    with np.load(ROOT/'data/reference.npz') as f:
        truth=f['xy_truth']
        cases=f['case']
        sites=f['site']
        spacing=np.c_[f['sx'],f['sy']]
    rows=[]; bycase=[]; summary=[]
    for seed,mode in RUNS:
        detail=inspect(seed,mode,sites,cases,spacing,truth)
        rows.extend(detail)
        for case in np.unique(cases):
            group=[r for r in detail if r['case']==case]
            bycase.append(dict(seed=seed,mode=mode,case=case,**summarize(group)))
        summary.append(dict(seed=seed,mode=mode,**summarize(detail)))
    write('候选覆盖逐位置.csv',rows)
    write('候选覆盖逐患者.csv',bycase)
    write('候选覆盖汇总.csv',summary)
    for r in summary:
        print(r)

if __name__=='__main__':
    main()

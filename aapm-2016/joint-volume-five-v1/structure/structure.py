"""Score five-slice counterfactual anatomy, separately from blind localization."""
from pathlib import Path
from collections import Counter, defaultdict
import argparse
import csv
import os

import numpy as np
from scipy import ndimage


OUT = Path(__file__).resolve().parent
STUDY = OUT.parent
OLD = STUDY.parent / 'joint-volume-v1'
LEVELS = (.35, .50, .65)
ARMS = ('raw', 'axial_average', 'standard', 'uncoupled', 'joint')
X, Y = np.mgrid[:65, :65]
NEIGHBORS = np.ones((3, 3, 3), dtype=bool)
WINDOWS = {'five': slice(None), 'central_three': slice(1,4)}


def write(filename, rows):
    temp = OUT / ('.'+filename+'.'+str(os.getpid())+'.tmp')
    with temp.open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(OUT/filename)


def score_connection(field, mask, disks, threshold):
    binary = (field >= threshold) & mask
    components, _ = ndimage.label(binary, NEIGHBORS)
    mid = components[len(field) // 2]
    ids = [np.unique(mid[d]) for d in disks]
    first, second = (a[a > 0] for a in ids)
    if not first.size or not second.size:
        return 'missing'
    return 'connected' if np.intersect1d(first, second).size else 'separate'


def roi(xy, spacing):
    radius = np.hypot((X-32) * spacing[0], (Y-32) * spacing[1])
    crop_mask = radius <= 12
    index = tuple(slice(a.min(), a.max()+1) for a in np.nonzero(crop_mask))
    disks = [(np.hypot((X-x)*spacing[0], (Y-y)*spacing[1]) <= 1.5)[index] for x, y in xy]
    return index, crop_mask[index], disks


def load_data():
    with np.load(STUDY / 'data/input.npz') as fp:
        raw = fp['vols']
        cases = fp['case']
        sites = fp['site']
        spacing = np.c_[fp['sx'], fp['sy']]
        assert list(fp['conditions']) == ['empty', 'nodules', 'vessel']
        np.testing.assert_array_equal(fp['z_offset_mm'], np.arange(-6., 6.1, 2.))
    with np.load(STUDY / 'data/reference.npz') as fp:
        ph = fp['signal'][:,:,1:-1]
        refs = fp['reference']
        xy = fp['xy_truth']
        tracks = fp['tracks'][:,:,1:-1]
        side = fp['branch_side']
        junction = fp['junction_z_mm']
        np.testing.assert_array_equal(fp['site'], sites)
        np.testing.assert_array_equal(fp['output_z_mm'], np.arange(-4., 4.1, 2.))
    assert refs.shape == ph.shape == (240, 3, 5, 65, 65)
    assert len(set(cases)) == 10 and len(set(sites)) == 240
    with np.load(OLD / 'data/input.npz') as fp:
        np.testing.assert_array_equal(cases, fp['case'])
        np.testing.assert_array_equal(sites, fp['site'])
        np.testing.assert_array_equal(raw[:,:,1:-1], fp['vols'])
    with np.load(OLD / 'data/reference.npz') as fp:
        np.testing.assert_array_equal(ph, fp['signal'])
        np.testing.assert_array_equal(tracks, fp['tracks'])
        np.testing.assert_array_equal(refs[:,:,1:4], fp['reference'])
    np.testing.assert_equal(ph[:,1,2], ph[:,2,2])
    near = np.where(side > 0, 4, 0)
    opposing = 4-near
    it = np.arange(len(sites))
    distances = np.linalg.norm((tracks[:,2,:,0] - tracks[:,2,:,1]) * spacing[:,None], axis=-1)
    assert (distances[it,near] == 0).all() and (distances[it,opposing] > 0).all()
    assert (distances[:,1:4] > 0).all()
    assert (np.abs(junction) > 2).all() and (np.abs(junction) < 4).all()
    write('合流覆盖逐位置.csv', [dict(case=cases[i], site=sites[i], true_merger_mm=junction[i],
            branch_side_outer_separation_mm=distances[i,near[i]],closest_inner_separation_mm=distances[i,1:4].min())
            for i in it])
    geoms=[]
    gt_rows=[]
    for i in it:
        index,mask,disks = roi(xy[i], spacing[i])
        template = -ph[i][:,:,index[0],index[1]]
        scale = min(template[1,2][d].max() for d in disks)
        assert scale > 0
        truth = {}
        for window, win in WINDOWS.items():
            for level in LEVELS:
                codes = tuple(score_connection(template[k,win], mask, disks, level*scale) for k in (1,2))
                truth[window,level] = codes
                gt_rows.append(dict(case=cases[i],site=sites[i],window=window,level=level,
                    gt_nodule=codes[0],gt_vessel=codes[1],eligible=int(codes==('separate','connected'))))
        geoms.append((index, mask, disks, scale, truth))
    write('模板可辨逐位置.csv', gt_rows)
    return raw, refs, ph, cases, sites, geoms


def run(seed):
    raw, refs, ph, cases, sites, geoms = load_data()
    metrics, topology = [], []
    for arm in ARMS:
        if arm == 'raw':
            images = raw[:,:,1:-1]
        elif arm == 'axial_average':
            images = (raw[:,:,:-2] + 2*raw[:,:,1:-1] + raw[:,:,2:]) * .25
        else:
            images = np.load(STUDY / 'render' / seed / (arm+'.npy'), mmap_mode='r')
        assert images.shape == refs.shape
        for i,(sl,mask,disks,scale,ground) in enumerate(geoms):
            subset = images[i][:,:,sl[0],sl[1]]
            assert np.isfinite(subset).all()
            cfg = dict(arm=arm,case=cases[i],site=sites[i])
            signals = subset[:1] - subset
            for window, win in WINDOWS.items():
                for level in LEVELS:
                    pred = tuple(score_connection(signals[k,win],mask,disks,level*scale) for k in (1,2))
                    gt = ground[window,level]
                    eligible = gt == ('separate','connected')
                    topology.append(dict(**cfg,window=window,level=level,eligible=int(eligible),
                        central_eligible=int(ground['central_three',level]==('separate','connected')),
                        gt_nodule=gt[0],gt_vessel=gt[1],out_nodule=pred[0],out_vessel=pred[1],
                        both=int(eligible and pred==gt),separate=int(eligible and pred[0]=='separate'),
                        connected=int(eligible and pred[1]=='connected')))
            both = subset[:,:,mask].astype(np.float64)
            resid = both[2] - both[1]
            true = ph[i,2,:,sl[0],sl[1]][:,mask] - ph[i,1,:,sl[0],sl[1]][:,mask]
            true = true.astype(np.float64)
            row = dict(**cfg)
            for label, indices in [('all',[0,1,3,4]), ('inner',[1,3]), ('outer',[0,4])]:
                observed, expected = resid[indices], true[indices]
                den = np.sum(expected**2)
                assert den > 0
                row['transfer_'+label] = np.sum(observed*expected)/den
                row['relative_error_'+label] = np.sqrt(np.sum((observed-expected)**2)/den)
            row['false_center_HU'] = abs(resid[2]).mean()
            targets = refs[i][:,:,sl[0],sl[1]][:,:,mask]
            mae = abs(both-targets).mean(axis=(1,2))
            row.update(dict(zip(('reference_mae_empty','reference_mae_nodules','reference_mae_vessel'),mae)))
            metrics.append(row)
    write(f'形态逐位置_{seed}.csv', metrics)
    write(f'连通逐位置_{seed}.csv', topology)
    pats = np.unique(cases)
    n = len(pats)
    boot = np.random.default_rng(819).integers(0,n,(5000,n))
    groups = defaultdict(list)
    for row in metrics:
        groups[row['arm'],row['case']].append(row)
    fields=list(metrics[0])[3:]
    totals=[]
    values={}
    for arm in ARMS:
        for key in fields:
            values[arm,key]=np.array([np.mean([r[key] for r in groups[arm,c]]) for c in pats])
        totals.append(dict(arm=arm,**{k:values[arm,k].mean() for k in fields}))
    write(f'形态汇总_{seed}.csv', totals)
    intervals=[]
    for key in fields:
        delta=values['joint',key] - values['uncoupled',key]
        lower,upper = np.quantile(delta[boot].mean(1),(.025,.975))
        intervals.append(dict(endpoint=key,delta=delta.mean(),lower=lower,upper=upper))
    group_topology=defaultdict(list)
    for row in topology:
        group_topology[row['arm'],row['window'],row['level']].append(row)
    totals=[]
    topology_patient={}
    for (arm,window,level),rows in group_topology.items():
        for subgroup in ('all','also_three','gained_by_expansion'):
            picks = [r for r in rows if r['eligible'] and
                     (subgroup=='all' or ((subgroup=='also_three')==bool(r['central_eligible'])))]
            counts = Counter(r['case'] for r in picks)
            num = Counter(r['case'] for r in picks if r['both'])
            topology_patient[arm,window,level,subgroup] = np.array([num[c] for c in pats]),np.array([counts[c] for c in pats])
            totals.append(dict(arm=arm,window=window,level=level,subgroup=subgroup,
                eligible=len(picks),both=sum(r['both'] for r in picks),
                nodule_separate=sum(r['separate'] for r in picks),vessel_connected=sum(r['connected'] for r in picks)))
    for window in WINDOWS:
        joint, den=topology_patient['joint',window,.50,'all']
        independent, _=topology_patient['uncoupled',window,.50,'all']
        delta=joint-independent
        num=delta[boot].sum(1)
        denom=den[boot].sum(1)
        vals=num[denom>0]/denom[denom>0]
        lower,upper=np.quantile(vals,(.025,.975))
        intervals.append(dict(endpoint='fraction_both_'+window,delta=delta.sum()/den.sum(),lower=lower,upper=upper))
    write(f'连通汇总_{seed}.csv', totals)
    write(f'联合相对逐层_{seed}.csv', intervals)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('seed',choices=['primary','repeat','geometry'])
    seed = parser.parse_args().seed
    if seed == 'geometry':
        load_data()
    else:
        run(seed)

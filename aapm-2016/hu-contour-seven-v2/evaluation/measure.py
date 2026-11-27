"""Evaluate the three fixed volume strategies without selecting an action based on outcomes."""
from collections import defaultdict
import csv
import json
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import ndimage

study = Path(__file__).resolve().parents[1]
data = study.parent
prior = data / 'hu-agent-paired-v3'
oracle = data / 'hu-oracle-seven-v1'
out = study / 'evaluation'
arms = ('baseline', 'old', 'uniform', 'adaptive')
models = ('clip_universal', 'liver_lesions', 'liver_vessels')
channels = {'clip_universal':1, 'liver_lesions':1, 'liver_vessels':2}
sites = {c:s for c,s in json.loads((oracle/'sites/sites.json').read_text())['cases'].items() if s}
ids = sorted(s['id'] for ss in sites.values() for s in ss)
retained = {'L067_5','L291_3','L291_5','L291_8'}
missed = set(ids)-retained
assert missed == {'L067_4','L096_3','L143_4'}


def read(path):
    with path.open(encoding='utf-8-sig',newline='') as file:
        return list(csv.DictReader(file))


def write(name, rows):
    path = out / name
    temp = path.with_suffix('.part')
    with temp.open('w', encoding='utf-8-sig', newline='') as file:
        writer = csv.DictWriter(file,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def combine(name):
    return [r for r in read(prior/'cad/results'/name) if r['arm']=='baseline'] + read(study/'cad/results'/name)


def mask_path(case, arm, model):
    base = prior if arm=='baseline' else study
    return base / 'cad/runs' / arm / model / f'{case}.nii.gz'


def vol_path(case,arm):
    if arm=='low':
        return data/'detectors-v1/ct'/f'{case}.nii'
    if arm=='routine':
        return data/'detectors-full-v1/ct'/f'{case}.nii'
    base = prior if arm=='baseline' else study
    return base/'generator'/f'{case}-{arm}.nii.gz'


refs = {r['lesion']:r for r in read(data/'blind-astra-v1/results/reference.csv')}


def hits():
    all_lesions = combine('per_lesion.csv')
    scored = combine('scored_candidates.csv')
    lookup = {(r['case'],r['arm'],r['model'],r['candidate']):r for r in scored}
    detected = defaultdict(set)
    locations = []
    for r in all_lesions:
        lid, arm, model = r['lesion'],r['arm'],r['model']
        hit = int(r['detected'])
        if hit:
            detected[arm,model].add(lid)
        if lid not in ids:
            continue
        ref = refs[lid]
        item = dict(case=r['case'],lesion=lid,diagnosis=ref['diagnosis'],arm=arm,model=model,detected=hit,
                    candidate=r['candidate'],covers_center=r['mask_covers_reference_center'],
                    xy_mm='',z_mm='',dist3d_mm='',volume_mm3='')
        if hit:
            c = lookup[(r['case'],arm,model,r['candidate'])]
            assert c['matched_lesion']==lid
            xy = np.hypot((float(c['x'])-float(ref['x']))*float(ref['sx']),
                          (float(c['y'])-float(ref['y']))*float(ref['sy']))
            dz = abs(float(c['z_mm'])-float(ref['z_mm']))
            item.update(xy_mm=round(xy,3),z_mm=round(dz,3),dist3d_mm=round(np.hypot(xy,dz),3),volume_mm3=c['volume_mm3'])
        locations.append(item)
    for arm in arms:
        detected[arm,'any'] = set.union(*(detected[arm,m] for m in models))
    assert len(all_lesions)==31*3*len(arms) and detected['baseline','any'].intersection(ids)==retained
    patients=combine('per_patient.csv')
    assert len(patients)==10*3*len(arms)
    summaries=[]
    for arm in arms:
        for model in (*models,'any'):
            h = detected[arm,model]
            hold = detected['baseline',model]
            ps = [r for r in patients if r['model']==model and r['arm']==arm]
            summaries.append(dict(arm=arm,model=model,hit_7=len(h.intersection(ids)),added_from_three='|'.join(sorted(missed&h)),
                    retained_from_four='|'.join(sorted(retained&h)),not_hit_among_original_four='|'.join(sorted(retained-h)),
                    model_target_losses_vs_baseline='|'.join(sorted((hold-h)&set(ids))),all_31=len(h),
                    other_gains='|'.join(sorted(h-hold-set(ids))),other_losses='|'.join(sorted(hold-h-set(ids))),
                    unmatched_10=sum(int(r['fp']) for r in ps) if ps else '',
                    unmatched_4=sum(int(r['fp']) for r in ps if r['case'] in sites) if ps else ''))
    write('三组与无引导的检出报警.csv',summaries)
    write('七灶逐模型定位毫米.csv',locations)
    write('逐例逐模型整卷报警.csv',[dict(case=r['case'],arm=r['arm'],model=r['model'],hit=r['tp'],unmatched=r['fp']) for r in patients])
    simple=[]
    for lid in ids:
        row=dict(lesion=lid,diagnosis=refs[lid]['diagnosis'])
        for a in arms:
            row[a]='|'.join(m for m in models if lid in detected[a,m])
        simple.append(row)
    write('七灶检出配对.csv',simple)


def hu():
    previous=read(oracle/'evaluation/配对五层HU.csv')
    prior_values={(r['lesion'],r['place'],int(r['offset'])):r for r in previous}
    rows=[]
    for case,marks in sites.items():
        vols={a:np.asanyarray(nib.load(vol_path(case,a)).dataobj) for a in (*arms,'low','routine')}
        liver=np.asanyarray(nib.load(data/'feedback-study-v2/whole/organ'/f'{case}.nii.gz').dataobj)
        xx,yy=np.ogrid[:liver.shape[0],:liver.shape[1]]
        for s in marks:
            ref=refs[s['id']]
            radius=float(ref['radius'])
            for place in ('target','sham'):
                xy=(s['x'],s['y']) if place=='target' else (s['sham_x'],s['sham_y'])
                dr=(xx-xy[0])**2+(yy-xy[1])**2
                core=dr <= max(2,round(.55*radius))**2
                ring=(dr>=np.ceil(1.3*radius)**2)&(dr<=round(2.05*radius)**2)
                for dz in s['planes']:
                    z=s['z']+dz
                    bg=ring & (liver[:,:,z]>0)
                    for arm,vol in vols.items():
                        c=vol[:,:,z][core].astype(float)
                        b=vol[:,:,z][bg].astype(float)
                        delta=round(float(b.mean()-c.mean()),3)
                        if arm in ('low','routine','baseline'):
                            assert abs(delta-float(prior_values[s['id'],place,dz][arm+'_ring_minus_core_hu']))<.002
                        rows.append(dict(case=case,lesion=s['id'],place=place,offset=dz,arm=arm,
                            ring_minus_core_HU=delta,ring_noise_MAD_HU=round(float(1.4826*np.median(abs(b-np.median(b)))),3),
                            core_mean_HU=round(float(c.mean()),3),ring_mean_HU=round(float(b.mean()),3),
                            ring_in_liver_fraction=round(float(bg.sum()/ring.sum()),3)))
    write('十四位置五层HU.csv',rows)

def component_relations(original, current, ncur):
    overlapping=(original>0)&(current>0)
    old_to_new=defaultdict(set)
    new_to_old=defaultdict(set)
    for code in np.unique(original[overlapping].astype(np.int64)*(ncur+1)+current[overlapping]):
        i,j=divmod(int(code),ncur+1)
        old_to_new[i].add(j)
        new_to_old[j].add(i)
    return old_to_new,new_to_old


def alarms():
    by_group=defaultdict(dict)
    for r in combine('scored_candidates.csv'):
        by_group[r['case'],r['arm'],r['model']][int(r['component'])]=r
    change=[]; local=[]; swaps=[]
    neighbors=np.ones((3,3,3),np.uint8)
    for case,marks in sites.items():
        source=nib.load(data/'detectors-v1/ct'/f'{case}.nii')
        sx,sy=map(float,source.header.get_zooms()[:2])
        zmap=np.array(json.loads((data/'detectors-v1/ct'/f'{case}.json').read_text())['z_mm'])
        for model in models:
            masks={a:(np.asanyarray(nib.load(mask_path(case,a,model)).dataobj)==channels[model]) for a in arms}
            region=np.zeros_like(masks['baseline'])
            for mask in masks.values():
                region|=mask
            limits=[]
            for other in ((1,2),(0,2),(0,1)):
                nonzero=np.flatnonzero(region.any(axis=other))
                limits.append(slice(nonzero[0],nonzero[-1]+1) if len(nonzero) else slice(0,1))
            box=tuple(limits)
            labels={a:ndimage.label(mask[box],structure=neighbors) for a,mask in masks.items()}
            for arm in arms:
                current,ncur=labels[arm]
                rows=by_group[case,arm,model]
                assert set(rows)==set(range(1,ncur+1))
                for previous in ('baseline','old'):
                    old,nold=labels[previous]
                    old_rows=by_group[case,previous,model]
                    fwd,back=component_relations(old,current,ncur)
                    new_fp={j for j,r in rows.items() if not r['matched_lesion'] and not back[j]}
                    gone_fp={i for i,r in old_rows.items() if not r['matched_lesion'] and not fwd[i]}
                    change.append(dict(case=case,model=model,reference=previous,arm=arm,
                                unmatched=sum(not r['matched_lesion'] for r in rows.values()),
                                new_disjoint_unmatched=len(new_fp),gone_disjoint_unmatched=len(gone_fp),
                                splits=sum(len(x)>1 for x in fwd.values()),merges=sum(len(x)>1 for x in back.values())))
                    for j,r in rows.items():
                        partners=back[j]
                        old_matches=sorted({old_rows[i]['matched_lesion'] for i in partners})
                        if not partners or set(old_matches)!={r['matched_lesion']}:
                            swaps.append(dict(case=case,model=model,reference=previous,arm=arm,candidate=r['candidate'],
                                   connected_baseline_ids='|'.join(map(str,sorted(partners))),previous_matches='|'.join(old_matches),now_matches=r['matched_lesion'],
                                   volume_mm3=r['volume_mm3'],x=r['x'],y=r['y'],z_mm=r['z_mm']))
                for s in marks:
                    x,y=s['sham_x'],s['sham_y']
                    rmm=s['radius_mm'];z=s['z']
                    xr=np.arange(max(0,int(np.floor(x-rmm/sx))),min(source.shape[0],int(np.ceil(x+rmm/sx))+1))
                    yr=np.arange(max(0,int(np.floor(y-rmm/sy))),min(source.shape[1],int(np.ceil(y+rmm/sy))+1))
                    circle=(((xr[:,None]-x)*sx)**2+((yr[None,:]-y)*sy)**2 <= rmm**2)
                    indices=np.where(circle)
                    mask_values={a:np.concatenate([m[xr[indices[0]],yr[indices[1]],z+idx] for idx in s['planes']]) for a,m in masks.items()}
                    local_ids=[];wide_ids=[]
                    zg=float(refs[s['id']]['z_mm'])
                    for j,r in rows.items():
                        if r['matched_lesion']:continue
                        dz=abs(float(r['z_mm'])-zg)
                        if np.hypot((float(r['x'])-x)*sx,(float(r['y'])-y)*sy)>rmm:continue
                        if int(abs(zmap-float(r['z_mm'])).argmin())-z in s['planes']:local_ids.append(j)
                        if dz <= max(3,min(8,rmm)):wide_ids.append(j)
                    val=mask_values[arm]
                    local.append(dict(case=case,pair=s['id'],model=model,arm=arm,
                                centers_5=len(local_ids),centers_match_tolerance=len(wide_ids),
                                positive_voxels=int(val.sum()),new_voxels_vs_baseline=int((val&~mask_values['baseline']).sum()),
                                new_voxels_vs_old=int((val&~mask_values['old']).sum()),
                                centers_5_ids='|'.join(map(str,local_ids)),centers_match_ids='|'.join(map(str,wide_ids))))
    write('全卷成分相对无引导及旧保护的变化.csv',change)
    write('配对背景区报警.csv',local)
    if swaps:
        write('新增成分或匹配对象变化.csv',swaps)


if __name__=='__main__':
    import sys
    tasks={'hu':hu,'hits':hits,'alarms':alarms}
    for task in sys.argv[1:] or tasks:
        tasks[task]()

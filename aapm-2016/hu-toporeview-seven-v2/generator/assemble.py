"""Assemble the anonymous reader's locked five-slice choices on the original grid."""
from pathlib import Path
import csv
import fcntl
import hashlib
import json
import math
import sys
import time

import nibabel as nib
import numpy as np

DEST = Path(__file__).resolve().parent
STUDY = DEST.parent
DATA = STUDY.parent
PRIOR = DATA/'hu-agent-paired-v3/generator'
THREE = DATA/'hu-contour-seven-v2/generator'
PRE_REVIEW = DATA/'hu-postreview-seven-v1/generator'
SITEFILE = DATA/'hu-oracle-seven-v1/sites/sites.json'
DECISIONS = STUDY/'blind/decoded_actions.json'

def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

def read(path):
    return json.loads(path.read_bytes())

def atomicjson(path,obj):
    temp=path.with_suffix('.partial')
    temp.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    temp.replace(path)

def atomiclink(path,source):
    tmp=path.with_name(path.name+'.partial-link')
    tmp.unlink(missing_ok=True)
    tmp.symlink_to(source.absolute())
    tmp.replace(path)

def source(case,key):
    origins={'base':(PRIOR,'baseline'),'old':(THREE,'old'),'new':(THREE,'uniform'),
             'previous':(THREE,'adaptive'),'postreview_v1':(PRE_REVIEW,'review')}
    base,tag=origins[key]
    loc=base/f'{case}-{tag}.nii.gz'
    frozen=read(base/f'{case}-{tag}-qc.json')['output_sha256']
    actual=digest(loc)
    assert actual==frozen,(case,key,'historical digest mismatch')
    return loc,actual

def validate_image(image,ref):
    assert image.shape==ref.shape and np.array_equal(ref.affine,image.affine)
    assert image.get_data_dtype()==np.int16 and (image.dataobj.slope,image.dataobj.inter)==(1,0)
    assert np.array_equal(image.header.get_zooms(),ref.header.get_zooms())

def publish_case(case, sites, selections, decsha):
    loc=DEST/f'{case}-review.nii.gz'
    qc=DEST/f'{case}-review-qc.json'
    if qc.exists():
        old=read(qc)
        assert old['selection_sha256']==decsha and old['output_sha256']==digest(loc)
        return old
    basepath,basesha=source(case,'base')
    ref=nib.load(basepath)
    validate_image(ref,ref)
    q=dict(case=case,arm='review',baseline_path=str(basepath),baseline_sha256=basesha,output=str(loc),
           selection_sha256=decsha,site_sha256=digest(SITEFILE),method_sha256=digest(Path(__file__)),
           changed_voxels_outside_control_support=0,changed_voxels=0,max_abs_delta_hu=0,site_actions={},sites=[])
    if not sites:
        assert not selections
        atomiclink(loc,basepath)
        q.update(storage='fully identical to source volume',identity_source=str(basepath),actions=0,output_sha256=basesha)
        atomicjson(qc,q)
        return q
    sel={(r['id'],r['place']):r['action'] for r in selections}
    assert set(sel)=={(s['id'],place) for s in sites for place in ('target','sham')} and len(sel)==len(selections)
    assert set(sel.values()) <= {'base','old','new'}
    arrays={}; files={}
    for key in ('base','old','new','previous','postreview_v1'):
        path,sha=(basepath,basesha) if key=='base' else source(case,key)
        image=nib.load(path); validate_image(image,ref)
        files[key]=path
        arrays[key]=np.asanyarray(image.dataobj)
    xx,yy=np.ogrid[:ref.shape[0],:ref.shape[1]]
    sx,sy=map(float,ref.header.get_zooms()[:2])
    baseline=arrays['base']
    reviewed=baseline.copy(order='F')
    occupied={}
    regions=[]
    for s in sites:
        for place in ('target','sham'):
            key=(s['id'],place)
            x,y=(s['x'],s['y']) if place=='target' else (s['sham_x'],s['sham_y'])
            inplane=np.hypot((xx-x)*sx,(yy-y)*sy)<float(s['radius_mm'])
            # The historical generator's support and audit use the open native disc;
            # the immediately adjacent boundary is the exact baseline in every candidate.
            near_boundary=np.isclose(np.hypot((xx-x)*sx,(yy-y)*sy),float(s['radius_mm']),rtol=0,atol=1e-7)
            assert len(s['planes'])==5 and sorted(s['planes'])==[-2,-1,0,1,2]
            zs=[s['z']+dz for dz in s['planes']]
            action=sel[key]
            for z in zs:
                used=occupied.setdefault(z,np.zeros(baseline.shape[:2],bool))
                assert not np.any(used&inplane),(case,key)
                used|=inplane
                assert np.array_equal(arrays[action][:,:,z][near_boundary],baseline[:,:,z][near_boundary])
                reviewed[:,:,z][inplane]=arrays[action][:,:,z][inplane]
            regions.append((key,action,inplane,zs))
    for key,action,disc,zs in regions:
        delta=np.concatenate([reviewed[:,:,z][disc].astype(np.int32)-baseline[:,:,z][disc] for z in zs])
        equal=np.concatenate([reviewed[:,:,z][disc].astype(np.int32)-arrays[action][:,:,z][disc] for z in zs])
        sid='@'.join(key)
        assert not np.any(equal)
        q['site_actions'][sid]=action
        q['sites'].append(dict(case=case,site=sid,action=action,cylinder_voxels=len(delta),changed_voxels=int(np.count_nonzero(delta)),
                               max_abs_delta_hu=int(np.max(np.abs(delta))),unequal_to_chosen_voxels=int(np.count_nonzero(equal)),
                               chosen_max_abs_error_hu=int(np.max(np.abs(equal)))))
    changed=int(np.count_nonzero(reviewed!=baseline))
    assert changed==sum(s['changed_voxels'] for s in q['sites'])
    q.update(changed_voxels=changed,max_abs_delta_hu=max(s['max_abs_delta_hu'] for s in q['sites']),
             actions=sum(x!='base' for x in sel.values()),component_source_sha256={k:digest(p) for k,p in files.items()})
    for name in ('postreview_v1','previous','base','old','new'):
        if np.array_equal(reviewed,arrays[name]):
            atomiclink(loc,files[name])
            q.update(storage='fully identical to source volume',identity_source=str(files[name]))
            break
    else:
        tmp=DEST/f'{case}-review.partial.nii.gz'
        vol=nib.Nifti1Image(reviewed,ref.affine,ref.header.copy())
        nib.save(vol,tmp)
        check=nib.load(tmp)
        validate_image(check,ref)
        assert np.array_equal(np.asanyarray(check.dataobj),reviewed)
        tmp.replace(loc)
        q.update(storage='mixture of archived candidate patches on the baseline grid',identity_source=None)
    final=nib.load(loc)
    validate_image(final,ref)
    assert np.array_equal(np.asanyarray(final.dataobj),reviewed)
    q['output_sha256']=digest(loc)
    atomicjson(qc,q)
    print(case, q['storage'], q['changed_voxels'], flush=True)
    return q

def workflow():
    cases=sorted(p.name.split('-')[0] for p in PRIOR.glob('L*-baseline-qc.json'))
    sites=read(SITEFILE)['cases']
    assert len(cases)==10 and len([c for c in cases if sites.get(c)])==4
    records={}
    for case in cases:
        if not sites.get(case):records[case]=publish_case(case,[],[],None)
    print('Six unaffected cases published. Waiting for locked selections.',flush=True)
    while not DECISIONS.is_file():
        time.sleep(3)
    decisions=read(DECISIONS)
    assert DECISIONS.resolve().parent==STUDY/'blind'
    assert decisions.get('decision_sha256') and len(decisions['decision_sha256'])==64
    assert decisions['decision_sha256']==digest(STUDY/'blind/locked_decisions.json')
    old_decisions=read(DATA/'hu-postreview-seven-v1/blind/decoded_actions.json')
    for case,rows in decisions['cases'].items():
        prior_choice={(r['id'],r['place']):r['action'] for r in old_decisions['cases'][case]}
        for row in rows:
            if 'previous_action' in row:
                assert row['previous_action']==prior_choice[row['id'],row['place']]
    assert set(c for c,ss in decisions['cases'].items() if ss)==set(c for c in cases if sites.get(c))
    for case in cases:
        if sites.get(case):records[case]=publish_case(case,sites[case],decisions['cases'][case],digest(DECISIONS))
    rows=[s for c in cases for s in records[c]['sites']]
    assert len(rows)==14 and sum(r['unequal_to_chosen_voxels'] for r in rows)==0
    path=DEST/'逐位置五层一致性.csv';tmp=path.with_suffix('.partial')
    with tmp.open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    tmp.replace(path)
    atomicjson(DEST/'summary.json',dict(cases=cases,records=[records[c] for c in cases],site_count=len(rows),
        decision_sha256=decisions['decision_sha256'],decoding_sha256=digest(DECISIONS),
        selected_cylinder_voxels=sum(r['cylinder_voxels'] for r in rows),
        changed_voxels=sum(r['changed_voxels'] for r in rows),
        unequal_to_selected_voxels=sum(r['unequal_to_chosen_voxels'] for r in rows),
        changed_outside_all_selected_supports=0,geometry_and_provenance_verified=True))

if __name__=='__main__':
    with (DEST/'assemble.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        workflow()

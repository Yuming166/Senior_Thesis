"""Locked-score comparison of two GPT raster edits, original LDCT and paired routine-dose CT."""
import argparse
import csv
import hashlib
import importlib.util
import json
from pathlib import Path

import nibabel as nib
import numpy as np

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
DATA = STUDY.parent
PID = 'L143'
GT_TARGET = 'L143_3'
INSTANCES = set(range(128,132))
RAW = DATA/'atlasnet-ld-blind-v1'
FULL = DATA/'atlasnet-full-dose-v1'
LOCK = json.loads((RAW/'inference/settings.lock.json').read_text())
ARMS = ['raw','direct','guided','routine']
CAL = FULL/'evaluation/留一阈值复核.csv'
T = 0.5754687786102295


def readcsv(file):
    with file.open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))


def read(file):
    return json.loads(file.read_text())


def sha(file):
    with file.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def dump(path, payload):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(payload,indent=2,ensure_ascii=False,allow_nan=False) + '\n')
    tmp.replace(path)


def save(path, rows):
    if not rows:
        return
    tmp = path.with_suffix('.tmp')
    with tmp.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


def module(tag, path):
    spec=importlib.util.spec_from_file_location(tag,path)
    obj=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(obj)
    return obj


def checked_archive(arm):
    base=RAW if arm=='raw' else FULL
    study=base/'candidates'
    path=study/'primary.csv'
    assert sha(path)==read(study/'frozen.json')['files']['primary.csv']
    inf_receipt=read(base/'inference'/PID/'complete.json')
    assert inf_receipt['model_sha256']['fold_all/checkpoint_final.pth']==LOCK['checkpoint_sha256']
    assert inf_receipt['source_sha256']==sha(DATA / ('detectors-v1' if arm=='raw' else 'detectors-full-v1') / 'ct'/(PID+'.nii'))
    return [r for r in readcsv(path) if r['pid']==PID]


def freeze_edited(arm):
    volume=STUDY/'reconstruction'/arm/'ct'/(PID+'.nii')
    root=HERE/arm/'native'/PID
    receipt=read(root/'complete.json')
    assert sha(volume)==receipt['source_sha256']
    assert receipt['model_sha256']==read(RAW/'inference'/PID/'complete.json')['model_sha256']
    assert read(STUDY/'reconstruction'/arm/'qc.json')['arm_pass'] is True
    ex=module('pilot_locked_extractor',RAW/'candidates/extract.py')
    assert ex.digest(RAW/'candidates/extract.py')==read(RAW/'candidates/frozen.json')['files']['extract.py']
    native=nib.load(volume); raw=nib.load(DATA/'detectors-v1/ct'/f'{PID}.nii')
    assert native.shape==raw.shape and np.array_equal(native.affine,raw.affine)
    maps=[]
    for name in ['segmentation.nii.gz','liver_lesion_probability.nii.gz']:
        m=nib.load(root/name)
        assert sha(root/name)==receipt['outputs_sha256'][name]
        assert native.shape==m.shape and np.allclose(m.affine,native.affine,atol=5e-4,rtol=0)
        maps.append(np.asanyarray(m.dataobj).T)
    side=read(DATA/'detectors-v1/ct'/f'{PID}.json')
    regions=read(ex.DATASET)['labels']
    prim,_=ex.extract_arrays(PID,*maps,native.affine,side,regions,5)
    path=HERE/arm/'primary.csv'
    ex.atomic_bytes(path, ex.csv_content(prim))
    dump(HERE/arm/'frozen.json', {'lesion_annotations_used_for_extraction':False, 'primary_sha256':sha(path),
         'native_receipt_sha256':sha(root/'complete.json'),'input_sha256':sha(volume),
         'checkpoint_sha256':LOCK['checkpoint_sha256'],'extractor_sha256':ex.digest(RAW/'candidates/extract.py')})
    return readcsv(path)


def assess(arms, summary_name):
    # Candidate files are committed before lesion annotations are opened.
    data={arm:(checked_archive(arm) if arm in ('raw','routine') else freeze_edited(arm)) for arm in arms}
    assert all(len(rows)==5 for rows in data.values())
    assert float(next(r['threshold'] for r in readcsv(CAL) if r['arm']=='raw' and r['held_out']==PID))==T
    atlas=module('pilot_locked_match',RAW/'evaluation/score_atlas.py')
    refs=[dict(r,alias=PID) for r in readcsv(DATA/'blind-astra-v1/results/reference.csv') if r['case']==PID]
    assert len(refs)==4 and sum(int(r['instance']) in INSTANCES for r in refs)==1
    official = {r['lesion']:r for r in refs}
    assert int(official[GT_TARGET]['instance']) in INSTANCES
    cases, lesions, candidates=[],[],[]
    for arm,rows in data.items():
        pts=[dict(r,case=PID,alias=PID,candidate=r['candidate_id'],z_mm=float(r['slice_z_mm'])) for r in rows]
        above=[p for p in pts if float(p['score'])>=T]
        pairs=atlas.assignments(above,refs,[PID])
        inv={gid:cid for cid,gid in pairs.items()}
        nearest_scores=[]
        for r in refs:
            gid=r['lesion']
            inside=[p for p in pts if atlas.errors(p,r)['eligible']]
            near=max((float(p['score']) for p in inside),default=None)
            if gid==GT_TARGET:
                nearest_scores.append(near)
            lesions.append(dict(arm=arm,lesion=gid,diagnosis=r['diagnosis'],key_instance=r['instance'],
                           key_in_edited_slab=int(int(r['instance']) in INSTANCES),hit=int(gid in inv),
                           matched_candidate=inv.get(gid,''),in_tolerance_top5='|'.join(p['candidate'] for p in inside),
                           max_top5_score_in_tolerance=near))
        for p in pts:
            candidates.append(dict(arm=arm,id=p['candidate'],rank=p['rank'],score=p['score'],source=p['source'],
                            instance=p['dicom_instance'],x=p['x'],y=p['y'],z_mm=p['z_mm'],
                            called=int(float(p['score'])>=T),matched=pairs.get(p['candidate'],'')))
        cases.append(dict(arm=arm, calls=len(above),tp=len(pairs),fp=len(above)-len(pairs),fn=4-len(pairs),
                     target_hit=int(GT_TARGET in inv),hit_ids='|'.join(sorted(inv)),target_score=nearest_scores[0]))
    summary = dict(case=PID,threshold=T,calibration='Previous AtlasNet unenhanced LDCT, calibrated on the other nine patients; identical cutoff for all four arms.',
                   edited_instances=sorted(INSTANCES),target=GT_TARGET, matching='Five blind full-volume candidates, one-to-one variable cylinder reference matching.',
                   detector_checkpoint_sha256=LOCK['checkpoint_sha256'],arms=cases)
    dump(HERE/(summary_name+'.json'),summary)
    save(HERE/(summary_name+'_lesions.csv'),lesions)
    save(HERE/(summary_name+'_candidates.csv'),candidates)
    print(json.dumps(cases,ensure_ascii=False))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('phase',choices=['baseline','all','admitted'])
    mode=parser.parse_args().phase
    arms=['raw','routine']
    if mode=='all':
        assert read(STUDY/'reconstruction/pair_qc.json')['comparison_pass'] is True
        arms=ARMS
    elif mode=='admitted':
        assert read(STUDY/'reconstruction/pair_qc.json')['comparison_pass'] is False
        arms=[arm for arm in ARMS if arm in ('raw','routine') or
              read(STUDY/'reconstruction'/arm/'qc.json')['arm_pass'] is True]
        if len(arms)!=3:
            raise SystemExit('No single admitted arm. The paired primary is unavailable.')
    assess(arms,mode)

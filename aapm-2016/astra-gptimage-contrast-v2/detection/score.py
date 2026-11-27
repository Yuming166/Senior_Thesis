"""Reuse the locked lesion scoring, then recount and inspect native L143_3 model activation."""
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
REPS = ('ref1','quant1','ref2','quant2')
PILOT = DATA/'astra-gptimage-paired-pilot-v1/detection'
spec = importlib.util.spec_from_file_location('previous_evaluation', PILOT/'assess.py')
v1 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(v1)
v1.HERE = HERE
v1.STUDY = STUDY


def score():
    qc = {r: json.loads((STUDY/'reconstruction'/r/'qc.json').read_text())['arm_pass'] for r in REPS}
    admitted = [r for r in REPS if qc[r]]
    arms = ['raw', *admitted, 'routine']
    v1.assess(arms, 'all')
    all_out = v1.read(HERE/'all.json')
    all_out['qc_pass'] = qc
    all_out['complete_primary_contrast_comparison'] = all(qc.values())
    v1.dump(HERE/'all.json', all_out)
    lesions = v1.readcsv(HERE/'all_lesions.csv')
    candidates = v1.readcsv(HERE/'all_candidates.csv')
    by_arm = {r['arm']:r for r in all_out['arms']}
    for a in arms:
        pos = {x['lesion'] for x in lesions if x['arm']==a and int(x['hit'])}
        n = sum(int(x['called']) for x in candidates if x['arm']==a)
        assert len(pos) == by_arm[a]['tp'] and n-len(pos) == by_arm[a]['fp']
    prior = v1.read(PILOT/'all.json')
    for anchor in ('raw','routine'):
        assert by_arm[anchor] == next(r for r in prior['arms'] if r['arm']==anchor)

    ref = next(r for r in v1.readcsv(DATA/'blind-astra-v1/results/reference.csv') if r['lesion']=='L143_3')
    zz = np.asarray(v1.read(DATA/'detectors-v1/ct/L143.json')['z_mm'])
    xc,yc,zc,rad = float(ref['x']),float(ref['y']),float(ref['z_mm']),float(ref['radius'])
    axial = max(3.,min(8.,rad*float(ref['sx'])))
    zids = np.flatnonzero(abs(zz-zc)<=axial)
    zbest=int(np.argmin(abs(zz-zc)))
    xx,yy=np.ogrid[:512,:512]
    spatial=(xx-xc)**2+(yy-yc)**2<=rad**2
    row_list=[]
    for a in arms:
        if a=='raw':
            folder = DATA/'atlasnet-ld-blind-v1/inference/L143'
        elif a=='routine':
            folder = DATA/'atlasnet-full-dose-v1/inference/L143'
        else:
            folder = HERE/a/'native/L143'
        vol=nib.load(folder/'liver_lesion_probability.nii.gz')
        cube=np.asarray(vol.dataobj[:,:,zids[0]:zids[-1]+1])
        mask=cube[spatial]
        row_list.append(dict(arm=a,lesion='L143_3',cylinder_max=float(mask.max()),
                 center_score=float(cube[int(xc),int(yc),zbest-zids[0]]),voxels=mask.size))
    assert all(x['voxels']==6597 for x in row_list)
    v1.save(HERE/'target_cylinder_scores.csv',row_list)
    print('All scoring complete', flush=True)


if __name__=='__main__':
    score()

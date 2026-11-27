"""Compute and seal the local decision for the 50 previously frozen native centers."""
import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import nibabel as nib
import numpy as np
from native_roi import assess, judgement


here = Path(__file__).resolve().parent
cohort = here.parents[1]
old = cohort / 'atlasnet-ld-blind-v1'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    if (here/'frozen.json').exists():
        raise FileExistsError('Decisions already frozen')
    rule = json.loads((here/'rule_lock.json').read_text())
    for name, digest in rule['members'].items():
        assert sha(here/name) == digest
    primary = old/'candidates/primary.csv'
    previous = json.loads((old/'candidates/frozen.json').read_text())
    assert sha(primary) == previous['files']['primary.csv']
    with primary.open(encoding='utf-8-sig') as handle:
        points = list(csv.DictReader(handle))
    assert len(points) == len({p['candidate_id'] for p in points}) == 50
    rows = []
    for pid in dict.fromkeys(p['pid'] for p in points):
        images = [nib.load(path) for path in (
            cohort/'detectors-v1/ct'/f'{pid}.nii',
            old/'inference'/pid/'segmentation.nii.gz',
            cohort/'detectors-v1/runs/liver_vessels'/f'{pid}.nii.gz')]
        ct, seg, ves = images
        assert all(im.shape==ct.shape and np.allclose(im.affine,ct.affine,rtol=0,atol=1e-5) for im in images)
        labels = np.asarray(seg.dataobj)
        liver = (labels>=14) & (labels<=31)
        vessels = np.asarray(ves.dataobj)==1
        for p in (p for p in points if p['pid']==pid):
            xyz = [float(p[k]) for k in ('x','y','z')]
            baseline = float(p['score'])
            local = assess(ct.dataobj, liver, vessels, xyz, ct.header.get_zooms())
            decision = judgement(baseline,local)
            rows.append(dict(pid=pid,candidate_id=p['candidate_id'],x=p['x'],y=p['y'],z=p['z'],
                             baseline_score=baseline, **local, **decision))
    path = here/'scores.csv'
    with path.open('w',newline='',encoding='utf-8-sig') as handle:
        writer = csv.DictWriter(handle,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    receipt = dict(utc=datetime.now(timezone.utc).isoformat(), scores_sha256=sha(path),
                   rule_sha256=sha(here/'rule_lock.json'),primary_sha256=sha(primary),
                   points=len(rows),patients=len({p['pid'] for p in rows}))
    marker = here/'frozen.tmp'
    marker.write_text(json.dumps(receipt,indent=2)+'\n')
    marker.replace(here/'frozen.json')


if __name__ == '__main__':
    main()

"""Verify the blinded HU crops directly against the quarter-dose DICOM pixel data."""
import csv
import io
import json
import re
import zipfile
from pathlib import Path

import nibabel as nib
import numpy as np
import pydicom

from pair_study import HERE, DATA, RAW, PACKET, ATLAS, KEY, read, sha, check_rules, assess, judgement


def main():
    check_rules()
    seal = read(HERE / 'score_lock.json')
    assert all(sha(HERE / p) == h for p,h in seal['files'].items())
    assert read(HERE.parent / 'features/rule_lock.json')['members']['native_roi.py'] == sha(HERE.parent / 'features/native_roi.py')
    with (HERE / 'blinded_scores.csv').open() as f:
        saved = {r['site']:r for r in csv.DictReader(f)}
    key = read(KEY)
    assert sha(KEY) == read(HERE / 'packet_lock.json')['key_sha256']
    n = 0
    archive_path = DATA / 'archives/train-quarter.zip'
    with zipfile.ZipFile(archive_path) as archive:
        index = {}
        for path in archive.namelist():
            if path.endswith('.IMA'):
                case = path.split('/')[1]
                instance = re.search(r'\.CT\.\d+\.(\d+)\.', path).group(1)
                k = (case,int(instance))
                assert k not in index
                index[k] = path
        for case in sorted({r['case'] for r in key}):
            meta = read(RAW / f'{case}.json')
            ct_image = nib.load(RAW / f'{case}.nii')
            atlas = np.asarray(nib.load(ATLAS / case / 'segmentation.nii.gz').dataobj)
            liver = (atlas>=14) & (atlas<=31)
            vessel = np.asarray(nib.load(DATA / 'detectors-v1/runs/liver_vessels' / f'{case}.nii.gz').dataobj) == 1
            for r in (r for r in key if r['case']==case):
                with np.load(PACKET / f"{r['code']}.npz") as packet:
                    copy = packet['hu']
                    hx,hy,_ = np.array(copy.shape)//2
                    for i in range(5):
                        z = r['z']+i-2
                        pos = (case,meta['instance'][z])
                        dicom = pydicom.dcmread(io.BytesIO(archive.read(index[pos])))
                        assert dicom.InstanceNumber == pos[1]
                        assert abs(float(dicom.ImagePositionPatient[2])-meta['z_mm'][z]) < 0.001
                        hu = dicom.pixel_array.astype(float) * float(dicom.RescaleSlope) + float(dicom.RescaleIntercept)
                        ref = hu[r['y']-hy:r['y']+hy+1, r['x']-hx:r['x']+hx+1]
                        assert np.array_equal(ref.T, copy[:,:,i])
                        n += 1
                s = saved[r['code']]
                local = assess(ct_image.dataobj,liver,vessel,[r['x'],r['y'],r['z']],ct_image.header.get_zooms())
                paired = judgement(float(s['atlas']),local)
                assert all(float(s[k]) == v for k,v in local.items())
                assert float(s['combined_score']) == paired['combined_score'] and s['decision'] == paired['decision']
    result = dict(archive=str(archive_path), known_sites=len(key), five_plane_patch_checks=n,
                  dicom_slope_intercept_and_each_native_patch_pixel='exact agreement',
                  raw_volume_vs_anonymous_patch_shared_scores='exact agreement at all sites',
                  sealed_score_hash_verified=sha(HERE / 'score_lock.json'),
                  native_roi_hash_agrees_with_fifty_candidate_rule=True)
    print(json.dumps(result,indent=2))


if __name__ == '__main__':
    main()

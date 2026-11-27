"""Independently check the frozen patient folds and exact old-arm composition."""
import csv
import numpy as np
import nibabel as nib
from old import anchors,H,D,V,paired
from render import read
source=read(V/'method-and-folds.json')
assert source['patients']==paired.weights_audit()
for path,expected in source['source_code'].items():
    from pathlib import Path
    assert paired.sha(Path(path))==expected,path
records=[]
for case,ss in anchors().items():
    if not ss:continue
    b=np.asarray(nib.load(V/f'{case}-baseline.nii.gz').dataobj)
    old=np.asarray(nib.load(H/f'{case}-old.nii.gz').dataobj)
    tar=np.asarray(nib.load(D/f'hu-oracle-seven-v1/generator/{case}-target_strong.nii.gz').dataobj)
    sham=np.asarray(nib.load(D/f'hu-oracle-seven-v1/generator/{case}-sham_strong.nii.gz').dataobj)
    overlap=diff=0
    for z in range(b.shape[2]):
        base=b[:,:,z].astype('int32')
        t=tar[:,:,z]-base;s=sham[:,:,z]-base
        overlap+=int(np.sum((t!=0)&(s!=0)))
        diff+=int(np.sum(t+s != old[:,:,z]-base))
    assert not overlap
    records.append(dict(case=case,overlapping_old_changed_voxels=overlap,joint_old_vs_independent_masks_voxels_different=diff,hash=paired.sha(H/f'{case}-old.nii.gz'),patient_excluded_from_training=case not in source['patients'][case]['train']))
with (H/'旧臂联合重放复核.csv').open('w',encoding='utf-8-sig',newline='') as f:
    w=csv.DictWriter(f,fieldnames=records[0]);w.writeheader();w.writerows(records)
print(records)

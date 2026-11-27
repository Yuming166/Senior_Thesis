"""Use the frozen CLIP model, fixed liver mask, and two operating points on quarter-dose CT."""
import json
import math
import os
import sys
from pathlib import Path

root = Path(__file__).resolve().parents[1]
baseline = root.parent / 'detectors-v1'
sys.path.insert(0, str(baseline/'code'))
import infer_universal as clip

import numpy as np
import torch
from scipy import ndimage as nd
from nibabel.processing import resample_from_to
import nibabel as nib

def run(net, case):
    original = nib.load(baseline/'ct'/f'{case}.nii')
    img = nib.as_closest_canonical(original)
    zoom = nib.affines.voxel_sizes(img.affine)
    grid = img.affine.copy()
    grid[:3,:3] *= 1.5/zoom
    shape = tuple(np.rint((np.array(img.shape)-1)*zoom/1.5+1).astype(int))
    raw = nib.Nifti1Image(img.get_fdata(dtype=np.float32),img.affine)
    x = resample_from_to(raw,(shape,grid),order=1,mode='nearest').get_fdata(dtype=np.float32)
    np.clip((x+175)/425,0,1,out=x)
    box = nd.find_objects((x>0).astype(np.uint8))[0]
    data = torch.from_numpy(np.ascontiguousarray(x[box]))[None,None]
    with torch.inference_mode():
        scores = clip.sliding_window_inference(data,(96,96,96),1,net,overlap=0.5,mode='gaussian',sw_device='cuda',device='cpu')
    liver = (scores[0,0]>0).numpy()
    components,n = nd.label(liver,np.ones((3,3,3)))
    if n:
        sizes=np.bincount(components.ravel()); sizes[0]=0
        liver=components==sizes.argmax()
    kernel=np.ones((5,5,5),bool)
    roi=nd.binary_dilation(nd.binary_closing(liver,kernel),kernel)
    tumor_scores=scores[0,1].numpy()
    target=root/'runs/clip_universal'
    for threshold in (.5,.3):
        mask=np.zeros(shape,np.uint8)
        mask[box]=(tumor_scores>math.log(threshold/(1-threshold))) & roi
        native=resample_from_to(nib.Nifti1Image(mask,grid),original,order=0)
        if threshold==.5:
            saved=nib.load(baseline/'runs/clip_universal'/f'{case}.nii.gz')
            delta=np.count_nonzero(np.asarray(native.dataobj)!=np.asarray(saved.dataobj))
            print(case,'default mask differing voxels',delta,flush=True)
            if delta:
                raise ValueError(f'{case} original mask mismatch: {delta}')
        else:
            tmp=target/f'{case}.partial.nii.gz'
            nib.save(native,tmp)
            tmp.replace(target/f'{case}.nii.gz')
    print('finished',case,flush=True)
if __name__=='__main__':
    torch.set_num_threads(4)
    model=clip.load_model()
    for case in sys.argv[1:]:
        run(model,case)

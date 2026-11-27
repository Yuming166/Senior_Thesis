"""Descriptive whole-organ quality checks without lesion annotations or scores."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
from scipy import ndimage

ROOT = Path(__file__).resolve().parent
AAPM = ROOT.parents[1]
CASES = ['L067', 'L096', 'L143', 'L291']
fig, axes = plt.subplots(4, 3, figsize=(11, 12))
info = []
for row, case in enumerate(CASES):
    ct = nib.load(AAPM/'detectors-v1/ct'/(case+'.nii'))
    organ = np.asarray(nib.load(AAPM/'feedback-study-v2/whole/organ'/(case+'.nii.gz')).dataobj)
    vessel = np.asarray(nib.load(ROOT/(case+'-vessel.nii.gz')).dataobj)
    bounds, = ndimage.find_objects(organ,max_label=1)
    roi = tuple(slice(max(0,s.start-5), min(sz,s.stop+5)) for s,sz in zip(bounds,organ.shape))
    v = vessel[roi].astype(bool)
    liver = organ[roi].astype(bool)
    image = np.asanyarray(ct.dataobj[roi])
    span = np.array(ct.header.get_zooms())
    labels, nc = ndimage.label(v, structure=np.ones((3,3,3)))
    cc_counts = np.bincount(labels.ravel())[1:]
    shell = ndimage.binary_dilation(v,iterations=2) & ~v & liver
    d = dict(case=case, components_26=int(nc), components_over_0p1_ml=int((cc_counts*np.prod(span)>=100).sum()),
             largest_fraction=float(cc_counts.max()/cc_counts.sum()), median_vessel_hu=float(np.median(image[v])),
             median_shell_hu=float(np.median(image[shell])), vessel_voxels=int(v.sum()))
    info.append(d)
    # A z level chosen only from the pre-existing whole-liver mask.
    z = int(np.argmax(liver.sum((0,1))))
    k = max(1,round(6 / span[2]))
    indices = slice(max(0,z-k), min(v.shape[2],z+k+1))
    mip = image[:,:,indices].max(2)
    slabmask = v[:,:,indices].any(2)
    axes[row,0].imshow(mip.T, cmap='gray', vmin=35, vmax=195, origin='lower',aspect=span[1]/span[0])
    axes[row,1].imshow(mip.T, cmap='gray', vmin=35, vmax=195, origin='lower',aspect=span[1]/span[0])
    axes[row,1].contour(slabmask.T.astype(float),levels=[.5],colors='lime',linewidths=.5)
    depth = v.sum(1).T * span[1]
    axes[row,2].imshow(depth, cmap='inferno', vmin=0,vmax=15,origin='lower',aspect=span[2]/span[0])
    axes[row,0].set_ylabel(case)
    for ax in axes[row]:
        ax.set_xticks([]); ax.set_yticks([])
for ax, title in zip(axes[0],['Low-dose axial MIP, ~12 mm','Vessel contours, same slab','Whole-liver coronal projection']):
    ax.set_title(title,fontsize=10)
plt.tight_layout()
fig.savefig(ROOT/'whole-liver-qc.png',dpi=125)
(ROOT/'whole-liver-qc.json').write_text(json.dumps(info,indent=2)+'\n')
print(info)

"""Post-hoc intensity check at the bridge voxels defined by the previous frozen detector."""
import json
from pathlib import Path
import numpy as np
import nibabel as nib
from scipy import ndimage
from score import prev,data,study,out,read,write,masks
case='L291'
maps=np.array(json.loads((data/'detectors-v1/ct/L291.json').read_text())['z_mm'])
z=int(np.flatnonzero(maps==-304)[0])
match=next(r for r in read(prev/'cad/results/scored_candidates.csv') if r['case']==case and r['model']=='liver_lesions' and r['arm']=='adaptive' and r['matched_lesion']=='L291_3')
mask=np.asarray(nib.load(masks(case,'adaptive','liver_lesions')).dataobj)==1
components,_=ndimage.label(mask,np.ones((3,3,3),np.uint8))
xx,yy=np.where(components[:,:,z]==int(match['component']))
assert len(xx)==9
files={'low':data/'detectors-v1/ct/L291.nii','baseline':data/'hu-agent-paired-v3/generator/L291-baseline.nii.gz',
       'old':prev/'generator/L291-old.nii.gz','uniform':prev/'generator/L291-uniform.nii.gz',
       'adaptive':prev/'generator/L291-adaptive.nii.gz','review':study/'generator/L291-review.nii.gz'}
values={k:np.asarray(nib.load(v).dataobj[:,:,z])[xx,yy] for k,v in files.items()}
rows=[]
for i in range(len(xx)):
    rows.append({'case':case,'x':int(xx[i]),'y':int(yy[i]),'z_mm':int(maps[z]),**{k:int(v[i]) for k,v in values.items()}})
write('既有连接层九个分割体素的图像HU.csv',rows)
for k,v in values.items():
    d=v.astype(float)-values['old']
    print(k, float(np.median(v)), [int(d.min()),int(d.max())], int(np.count_nonzero(d)))

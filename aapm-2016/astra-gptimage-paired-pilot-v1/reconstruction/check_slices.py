"""Descriptive cross-panel alignment after quantitative reconstruction quality checks."""
import json

import nibabel as nib
import numpy as np
from PIL import Image
from scipy import ndimage as nd

from reconstruct import ARMS, HERE, STUDY, XX, YY, body_mask, ncc, save_json, shift_moving

m=json.loads((STUDY/'inputs/manifest.json').read_text())
source=Image.open(m['image']).convert('L')
ref=[np.array(source.crop(tuple(p['bbox_xyxy'])),dtype='float32') for p in m['panels']]
ni=nib.load(m['source_nifti'])
include=np.ones_like(ref[0],dtype=bool)
for p in m['panels']:
    hu=np.asarray(ni.dataobj[:,:,p['z_index']],dtype='float32').T
    include &= body_mask(hu)
include &= ((XX-181)**2+(YY-240)**2)>48**2
truth=[nd.gaussian_filter(im,1.5) for im in ref]
results={}
for arm in ARMS:
    with Image.open(STUDY/'outputs'/f'{arm}.png') as image:
        rendered=image.convert('L')
    w,h=rendered.size
    qc=json.loads((HERE/arm/'qc.json').read_text())
    actual=[]
    for panel,tr in zip(m['panels'],qc['panels']):
        box=tuple(round(c*(w if i%2==0 else h)/1024) for i,c in enumerate(panel['bbox_xyxy']))
        pix=np.asarray(rendered.crop(box).resize((512,512),Image.Resampling.LANCZOS),dtype='float32')
        aligned=shift_moving(pix,tr['moving_sample_dy_px'],tr['moving_sample_dx_px'])
        actual.append(nd.gaussian_filter(aligned,1.5))
    mat=np.array([[ncc(a[include],b[include]) for b in truth] for a in actual])
    def adjacent_rms(stack):
        return [float(np.sqrt(np.mean(np.square(x[include]-y[include])))) for x,y in zip(stack,stack[1:])]
    results[arm]={'correlation_of_each_output_with_each_source':mat.tolist(),
                  'best_source_panel_in_original_order':np.argmax(mat,axis=1).tolist(),
                  'native_source_adjacent_slice_display_rms':adjacent_rms(truth),
                  'output_adjacent_slice_display_rms':adjacent_rms(actual)}
save_json(HERE/'cross_slice_qc.json',results)
for a,v in results.items():
    print(a,v['best_source_panel_in_original_order'],v['native_source_adjacent_slice_display_rms'],v['output_adjacent_slice_display_rms'])

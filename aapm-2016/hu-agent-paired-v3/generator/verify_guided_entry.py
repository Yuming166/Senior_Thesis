"""Exercise provided guidance on an anatomy-derived geometric point in a temporary directory."""
from pathlib import Path
import tempfile
import json
import numpy as np
import torch
import paired

original=paired.OUT
case=paired.CASES[0]
fold=paired.weights_audit()[case]
method=paired.sha(original/'method-and-folds.json')
ct,raw,mask,_,_=paired.read_files(case)
plane=int(np.argmax(mask.sum(axis=(0,1))))
x,y=np.argwhere(mask[:,:,plane])[int(mask[:,:,plane].sum()//2)]
rows=[{'id':'geometry-smoke-1','x':int(x),'y':int(y),'z':plane,'radius_mm':8.0,'planes':[-1,0,1],'action':'protect'},
      {'id':'geometry-smoke-2','x':int(x+4),'y':int(y+4),'z':plane,'radius_mm':6.0,'planes':[0,1],'action':'weak'}]
torch.set_num_threads(3)
torch.set_float32_matmul_precision('high')
torch.backends.cudnn.benchmark=False
dev=torch.device('cuda:0')
torch.cuda.set_per_process_memory_fraction(.055,dev)
net=paired.strong.load_for(case,dev)
with tempfile.TemporaryDirectory() as scratch:
    paired.OUT=Path(scratch)
    for key in ['baseline.nii.gz','baseline-qc.json']:
        (paired.OUT/f'{case}-{key}').symlink_to(original/f'{case}-{key}')
    paired.guided(case,rows,'anatomical-smoke-test-only',net,dev,method,fold)
    report=json.loads((paired.OUT/f'{case}-guided-qc.json').read_text())
    assert report['changed_voxels']>0 and report['by_tier_changed_voxels']['overlap']>0
    print(json.dumps({k:report[k] for k in ['by_tier_changed_voxels','changed_voxels_outside_control_support','same_seed_and_checkpoint_verified_on_all_guided_slices','max_abs_delta_hu']}))

from pathlib import Path
import numpy as np,nibabel as ni
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from full_metrics import write
r=Path(__file__).resolve().parents[1];rows=[]
for c in ['L067','L143']:
    ps=[r/'raw-runs/liver_lesions'/f'{c}.nii.gz',r.parent/'detectors-v1/runs/liver_lesions'/f'{c}.nii.gz']
    ims=[ni.load(p) for p in ps];a,b=[np.asarray(im.dataobj)==1 for im in ims];i=np.count_nonzero(a & b);dif=np.count_nonzero(a!=b)
    rows.append({'病例':c,'重跑与原记录肿瘤标签不一致的体素数':dif,'两次掩膜Dice':round(2*i/(a.sum()+b.sum()),7) if i else 0})
write(r/'results/原图跨设备复核.csv',rows);print(rows)

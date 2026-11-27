"""Flag mask intersections with the reference key-slice disk; never count these as detections."""
import json
from pathlib import Path
import nibabel as nib
import numpy as np
from local_contrast import read,write,root,project

def main():
    references=read(project/'blind-astra-v1/results/reference.csv')
    groups={r['病灶']:r['分组'] for r in read(root/'results/逐病灶局部对比度.csv')}
    labels={'clip_universal':1,'liver_lesions':1,'liver_vessels':2}
    out={g['lesion']:{'病灶':g['lesion'],'分组':groups[g['lesion']]} for g in references}
    for case in sorted({r['case'] for r in references}):
        for name,folder in [('低剂量','detectors-v1'),('常规剂量','detectors-full-v1')]:
            run=project/folder
            positions=json.loads((run/'ct'/f'{case}.json').read_text())['instance']
            for model,value in labels.items():
                mask=np.asanyarray(nib.load(run/'runs'/model/f'{case}.nii.gz').dataobj)
                for g in references:
                    if g['case']!=case:continue
                    k=positions.index(int(g['instance']))
                    x,y,r=(float(g[key]) for key in ['x','y','radius'])
                    xx,yy=np.ogrid[:mask.shape[0],:mask.shape[1]]
                    disk=((xx-x)**2+(yy-y)**2<=r**2)
                    out[g['lesion']][name+'_'+model+'_标圈内阳性像素数']=int(np.count_nonzero(mask[:,:,k][disk]==value))
    rows=list(out.values())
    write(root/'results/关键层标圈与掩膜重叠.csv',rows)
    for g in sorted(set(groups.values())):
        sub=[r for r in rows if r['分组']==g]
        for dose in ['低剂量','常规剂量']:
            yes=[r['病灶'] for r in sub if any(r[dose+'_'+m+'_标圈内阳性像素数']>0 for m in labels)]
            print(g,dose,len(yes),'/',len(sub),yes)
if __name__=='__main__':main()

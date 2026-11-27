"""Check mixed-arm localization and numerically bound inter-site interactions."""
import csv
import nibabel as nib
import numpy as np
from old import anchors,H,V
from render import choice_map

def main():
    records=[]
    for case,sites in anchors().items():
        if not sites:continue
        actions=choice_map(case,sites,'adaptive')
        files={'base':V/f'{case}-baseline.nii.gz','old':H/f'{case}-old.nii.gz',
               'new':H/f'{case}-uniform.nii.gz','adaptive':H/f'{case}-adaptive.nii.gz'}
        ct=nib.load(files['base'])
        volumes={k:np.asarray(nib.load(path).dataobj) for k,path in files.items()}
        sx,sy=ct.header.get_zooms()[:2]
        xx,yy=np.ogrid[:ct.shape[0],:ct.shape[1]]
        for site in sites:
            aid=site['id'];selected=actions[aid]
            circle=np.hypot((xx-site['x'])*sx,(yy-site['y'])*sy)<site['radius_mm']
            per_z=[]
            for dz in site['planes']:
                z=site['z']+dz
                a=volumes['adaptive'][:,:,z][circle].astype('int32')
                p=volumes[selected][:,:,z][circle].astype('int32')
                per_z.append(a-p)
            diff=np.concatenate(per_z)
            records.append(dict(case=case,location=aid,chosen_action=selected,checked_cylinder_voxels=len(diff),
                           unequal_to_full_chosen_arm_voxels=int(np.count_nonzero(diff)),max_abs_error_hu=int(np.abs(diff).max()),
                           positive_differences=int((diff>0).sum()),negative_differences=int((diff<0).sum())))
        del volumes
    output=H/'自适应动作与对应固定臂逐点一致性.csv'
    with output.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=records[0]);w.writeheader();w.writerows(records)
    print('SITES',len(records),'VOXELS',sum(r['checked_cylinder_voxels'] for r in records),'DIFFERENCES',sum(r['unequal_to_full_chosen_arm_voxels'] for r in records),'MAX',max(r['max_abs_error_hu'] for r in records),flush=True)

if __name__=='__main__':main()

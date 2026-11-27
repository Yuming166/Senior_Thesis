"""Trace unmatched alarms using original components, with position and mask-overlap endpoints."""
from pathlib import Path
from collections import Counter,defaultdict
import json
import numpy as np
import nibabel as nib
from scipy import ndimage
from paired_results import root,data,prior,out,arms,models,study_sites,tables,write

labels={'clip_universal':1,'liver_lesions':1,'liver_vessels':2}

def load_mask(path,model):
    img=nib.load(path)
    return np.asarray(img.dataobj)==labels[model]

def tight_box(arr):
    if not arr.any():return None
    slices=[]
    for axis,other in enumerate(((1,2),(0,2),(0,1))):
        occupied=np.flatnonzero(arr.any(axis=other))
        slices.append(slice(int(occupied[0]),int(occupied[-1])+1))
    return tuple(slices)

def main():
    table=tables('scored_candidates.csv')
    groups=defaultdict(dict)
    for r in table:groups[r['case'],r['arm'],r['model']][int(r['component'])]=r
    local=[];changes=[]
    for case,sites in study_sites().items():
        source=nib.load(data/'detectors-v1/ct'/f'{case}.nii')
        sx,sy=source.header.get_zooms()[:2]
        zs=np.array(json.loads((data/'detectors-v1/ct'/f'{case}.json').read_text())['z_mm'])
        for m in models:
            baseline=load_mask(prior/'cad/runs/baseline'/m/f'{case}.nii.gz',m)
            orig=groups[case,'baseline',m]
            for arm in arms:
                current=baseline if arm=='baseline' else load_mask(root/'cad/runs'/arm/m/f'{case}.nii.gz',m)
                rows=groups[case,arm,m]
                box=tight_box(baseline|current)
                overlap_base=defaultdict(set);overlap_current=defaultdict(set)
                if box is not None:
                    b,nb=ndimage.label(baseline[box],structure=np.ones((3,3,3),np.uint8))
                    n,nn=ndimage.label(current[box],structure=np.ones((3,3,3),np.uint8))
                    assert set(orig)==set(range(1,nb+1)) and set(rows)==set(range(1,nn+1)),(case,m,arm)
                    both=(b>0)&(n>0)
                    for code in np.unique(b[both].astype(np.int64)*(nn+1)+n[both]):
                        i,j=divmod(int(code),nn+1);overlap_base[i].add(j);overlap_current[j].add(i)
                else: assert not rows and not orig
                gains={j for j,r in rows.items() if not r['matched_lesion'] and not overlap_current[j]}
                lost={i for i,r in orig.items() if not r['matched_lesion'] and not overlap_base[i]}
                idx=lambda ids: '|'.join(str(n) for n in sorted(ids))
                changes.append(dict(case=case,arm=arm,model=m,
                    unmatched_count=sum(not r['matched_lesion'] for r in rows.values()),
                    entirely_new_unmatched=len(gains),completely_lost_unmatched=len(lost),
                    new_component_ids=idx(gains),vanished_baseline_ids=idx(lost),
                    old_components_splitting=sum(len(j)>1 for j in overlap_base.values()),
                    new_components_merging=sum(len(i)>1 for i in overlap_current.values()),
                    changed_segmentation_voxels=int(np.count_nonzero(baseline!=current))))
                for s in sites:
                    r=s['radius_mm'];z=int(s['z'])
                    for place in ['sham','target']:
                        x,y=(s['sham_x'],s['sham_y']) if place=='sham' else (s['x'],s['y'])
                        inside=[]
                        for j,pred in rows.items():
                            if pred['matched_lesion']:continue
                            cz=int(np.abs(zs-float(pred['z_mm'])).argmin())
                            if cz-z in s['planes'] and np.hypot(sx*(float(pred['x'])-x),sy*(float(pred['y'])-y))<=r:
                                inside.append(j)
                        x0,x1=max(0,int(np.floor(x-r/sx))),min(current.shape[0],int(np.ceil(x+r/sx))+1)
                        y0,y1=max(0,int(np.floor(y-r/sy))),min(current.shape[1],int(np.ceil(y+r/sy))+1)
                        xx,yy=np.ogrid[x0:x1,y0:y1]
                        circle=np.hypot(sx*(xx-x),sy*(yy-y))<=r
                        oldpx=newpx=addedpx=lostpx=0
                        for dz in s['planes']:
                            old=baseline[x0:x1,y0:y1,z+dz][circle];new=current[x0:x1,y0:y1,z+dz][circle]
                            oldpx+=int(old.sum());newpx+=int(new.sum())
                            addedpx+=int(np.sum(new & ~old));lostpx+=int(np.sum(old & ~new))
                        local.append(dict(case=case,location=s['id'],place=place,arm=arm,model=m,
                                      unmatched_centers=len(inside),center_ids=idx(inside),
                                      entirely_new_unmatched_centers=len(gains.intersection(inside)),
                                      old_positive_voxels=oldpx,positive_voxels=newpx,newly_positive_voxels=addedpx,
                                      lost_positive_voxels=lostpx))
    write('匹配区域报警.csv',local)
    write('全卷新发消失未匹配成分.csv',changes)

if __name__=='__main__':main()

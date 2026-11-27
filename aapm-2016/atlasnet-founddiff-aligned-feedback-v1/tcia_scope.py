"""Test the paired routine values over exactly the allowed local action."""
import argparse
import json
from pathlib import Path

import nibabel as nib
import numpy as np

from cap_prepare import sha, write_json
from cap_score import DETECTOR, THRESHOLD, read, spatial
from tcia_index import STUDY
from tcia_localize import fetch_frames
from tcia_screen import labeled, points, table


def reference(case,target=None):
    report=read(STUDY/"results"/(case+"_机制筛查.json"))
    arm="scope" if target is None else "scope-"+target
    if target is None:
        target=report["first_for_scope_test"]
    if not target:
        return False
    assert target in report["complete_routine_only_metastases"]
    location=STUDY/"data"/"pilot"/case
    base=location/"founddiff.nii"
    high=location/"routine.nii"
    proof=read(location/"pair_verified.json")
    assert sha(base)==read(base.with_suffix(".json"))["sha256"]
    assert sha(high)==proof["archive_sha256"]["routine"]
    current=nib.load(base)
    teacher=nib.load(high)
    assert current.shape==teacher.shape and np.array_equal(current.affine,teacher.affine)
    ref,_=labeled(case,teacher)
    site=next(x for x in ref if x["lesion"]==target)
    x,y,z=[int(round(float(site["native_"+a]))) for a in "xyz"]
    hx,hy=(int(round(16/float(site[k]))) for k in ("sx","sy"))
    box=(slice(x-hx,x+hx),slice(y-hy,y+hy),slice(z-1,z+2))
    assert all(0<=s.start<s.stop<=n for s,n in zip(box,current.shape))
    study=current.get_fdata(dtype=np.float32)
    native=study.copy()
    axes=[np.minimum(np.minimum(np.arange(1,len_+1),np.arange(len_,0,-1))/3,1).astype(np.float32)
          for len_ in (2*hx,2*hy)]
    truth=teacher.get_fdata(dtype=np.float32)[box]
    weight=axes[0][:,None,None]*axes[1][None,:,None]
    study[box]=native[box]+weight*(truth-native[box])
    changed=study!=native
    assert changed.sum()==np.count_nonzero(changed[box]) and changed.any()
    out=location/(arm+".nii")
    hdr=current.header.copy()
    hdr.set_data_dtype(np.float32)
    pending=out.with_suffix(".partial.nii")
    nib.save(nib.Nifti1Image(study,current.affine,hdr),pending)
    pending.replace(out)
    write_json(out.with_suffix(".json"),dict(case=case,target=target,training_only=True,sha256=sha(out),
               input_f_sha256=sha(base),input_routine_sha256=sha(high),support_xyz=[[s.start,s.stop] for s in box],
               nominal_inplane_width_mm=32,modified_native_axial_planes=3,taper_pixels=3,changed_voxels=int(changed.sum())))
    print(case,target,"scope written",flush=True)
    return True


def evaluate(case,target=None):
    location=STUDY/"data"/"pilot"/case
    proof=read(location/"pair_verified.json")
    arm="scope" if target is None else "scope-"+target
    meta=read(location/(arm+".json"))
    frame=fetch_frames(location,proof["series_uids"]["routine"]["uid"])
    geo=dict(case=case,z_mm=[r[0] for r in frame],instance=[r[1] for r in frame])
    refs,_=labeled(case,nib.load(location/"routine.nii"))
    candidates,_=points(case,arm,geo,read(DETECTOR/"inference/L143/complete.json"))
    suffix="_"+target if target else ""
    write_json(STUDY/"admin"/(case+"_同范围候选冻结"+suffix+".json"),candidates)
    points_above=[p for p in candidates if float(p["score"])>=THRESHOLD]
    assignments=spatial.assignments(points_above,refs,[case])
    base=read(STUDY/"results"/(case+"_机制筛查.json"))
    found=set(assignments.values())
    legacy=set(base["matched_f"])
    detail=dict(case=case,target=meta["target"],arm=arm,target_recovered=meta["target"] in found,
                hits=sorted(found),new=sorted(found-legacy),lost=sorted(legacy-found),
                unmatched=len(points_above)-len(assignments),scope=meta["support_xyz"])
    write_json(STUDY/"results"/(case+"_同范围转移灶结果"+suffix+".json"),detail)
    print(detail,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("case")
    p.add_argument("--target")
    p.add_argument("--evaluate",action="store_true")
    a=p.parse_args()
    if a.evaluate:
        evaluate(a.case,a.target)
    else:
        reference(a.case,a.target)

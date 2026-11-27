"""Decompose paired HU error changes by lesion status and remaining liver tissue."""
import argparse

import nibabel as nib
import numpy as np

from multi_common import ARMS, EXP, OLD, protocol
from shared_common import MODEL, OUT, THRESHOLD, cohorts, locate, read, sha, write_rows
from shared_score import freeze, refs, source, spatial


REGIONS=("baseline_detected_metastasis","other_metastasis","other_confirmed_finding","remaining_liver")


def footprint(row, shape, spacing):
    x,y,z=(float(row["native_"+k]) for k in "xyz")
    sx,sy,sz=spacing
    r=max(2.5,min(15.,row["radius"]*min(sx,sy)+3))
    dx,dy,dz=(int(np.ceil(q)) for q in (r/sx,r/sy,4.5/sz))
    box=tuple(slice(max(0,round(q)-w),min(n,round(q)+w+1)) for q,w,n in zip((x,y,z),(dx,dy,dz),shape))
    gx,gy,gz=np.ogrid[box[0].start:box[0].stop,box[1].start:box[1].stop,box[2].start:box[2].stop]
    return box,(np.hypot((gx-x)*sx,(gy-y)*sy)<=r) & (np.abs(gz-z)*sz<=4.5)


def record(case, arm, name, edit, base_error, error):
    n=int(edit.size)
    return dict(case=case,arm=arm,region=name,n=n,modified_fraction=float(np.count_nonzero(edit)/n) if n else "",
        edit_mae_hu=float(np.abs(edit).mean()) if n else "", signed_edit_mean_hu=float(edit.mean()) if n else "",
        founddiff_mae_hu=float(base_error.mean()) if n else "",arm_mae_hu=float(error.mean()) if n else "",
        delta_mae_hu=float((error-base_error).mean()) if n else "",
        absolute_error_delta_sum=float((error-base_error).sum(dtype=np.float64)))


def run(previous):
    protocol()
    cases=cohorts()["validation"]
    names=OLD[1:] if previous else (*OLD[1:],*ARMS)
    image_rows=[]
    lesion_rows=[]
    labels=read(MODEL/"dataset.json")["labels"]["liver"]
    for case in cases:
        fd, maps = source(case,"founddiff","validation")
        routine=locate(case)/"routine.nii"
        assert sha(routine)==read(routine.with_name("pair_verified.json"))["archive_sha256"]["routine"]
        seg=nib.load(maps/"segmentation.nii.gz")
        base=nib.load(fd)
        nd=nib.load(routine)
        assert base.shape==nd.shape==seg.shape and np.allclose(base.affine,nd.affine)
        foundation=base.get_fdata(dtype=np.float32)
        reference=nd.get_fdata(dtype=np.float32)
        baseline=np.abs(foundation-reference)
        liver=np.isin(np.asanyarray(seg.dataobj),labels)
        gt,_=refs(case,base)
        baseline_candidates=freeze(case,"founddiff","validation")
        retained=set(spatial.assignments([p for p in baseline_candidates if p["score"]>=THRESHOLD],gt,[case]).values())
        spacing=base.header.get_zooms()[:3]
        region=np.zeros(shape=base.shape,dtype=np.uint8)
        rois=[]
        # Lower indices take priority if two annotated neighborhoods overlap.
        for r in gt:
            met=r["diagnosis"]=="Cancer (metastasis)"
            idx=(1 if r["lesion"] in retained else 2) if met else 3
            box,mask=footprint(r,base.shape,spacing)
            block=region[box]
            choose=mask & ((block==0)|(idx<block))
            block[choose]=idx
            if met:
                rois.append((r["lesion"],box,mask,idx))
        usable_regions={name:liver & (region==i) for name,i in zip(REGIONS,(1,2,3,0))}
        assert sum(int(a.sum()) for a in usable_regions.values())==int(liver.sum())
        for arm in names:
            path,_=source(case,arm,"validation")
            if not path.is_file() or not path.with_suffix(".json").is_file():
                continue
            assert sha(path)==read(path.with_suffix(".json"))["sha256"]
            variant=nib.load(path)
            assert variant.shape==base.shape and np.array_equal(variant.affine,base.affine)
            arr=variant.get_fdata(dtype=np.float32)
            delta=arr-foundation
            err=np.abs(arr-reference)
            current=[record(case,arm,name,delta[used],baseline[used],err[used]) for name,used in usable_regions.items()]
            liver_row=record(case,arm,"whole_liver",delta[liver],baseline[liver],err[liver])
            assert abs(sum(r["absolute_error_delta_sum"] for r in current)-liver_row["absolute_error_delta_sum"])<.02
            image_rows.extend((*current,liver_row))
            for lesion,box,mask,idx in rois:
                row=record(case,arm,REGIONS[idx-1],delta[box][mask],baseline[box][mask],err[box][mask])
                lesion_rows.append(dict(lesion=lesion,**row))
        print("regions",case,flush=True)
    suffix="_previous" if previous else ""
    write_rows(EXP/"results"/f"HU空间误差分解{suffix}.csv",image_rows)
    write_rows(EXP/"results"/f"HU转移灶邻域{suffix}.csv",lesion_rows)


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--previous",action="store_true")
    run(p.parse_args().previous)

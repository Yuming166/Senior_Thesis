"""Prepare Mayo adaptation with verified points and image variants frozen beforehand."""
from concurrent.futures import ThreadPoolExecutor

import nibabel as nib
import numpy as np
from scipy.ndimage import zoom

from common3d_data import EXP, SPACING, setup
from selective_folds import load_low
from shared_common import OUT, locate, read, save, sha, write_rows
from shared_score import refs


TRAIN_ARMS=("low","founddiff","fidelity")
EVAL_ARMS=(*TRAIN_ARMS,"routine")
NEGATIVE=("cyst","hemangioma","fat","benign","calcification","perfusion","focal")


def view_paths(case,test=False):
    native=locate(case)
    a,b=native/"low.nii",native/"founddiff.nii"
    stamp=read(b.with_suffix(".json"))
    assert sha(a)==stamp["ld_sha256"] and sha(b)==stamp["sha256"]
    if test:
        pred=OUT/"inputs/multi_A_time"/(case+".nii")
        z=read(pred.with_suffix(".json"))
        assert z["blind_low_dose_only"] and z["founddiff_sha256"]==stamp["sha256"]
    else:
        pred=OUT/"selective/oof"/(case+".nii")
        z=read(pred.with_suffix(".json"))
        assert case in z["excluded"] and case not in z["trained_on"]
    assert sha(pred)==z["sha256"]
    paths=dict(low=a,founddiff=b,fidelity=pred)
    if test:
        nd=native/"routine.nii"
        assert sha(nd)==read(native/"pair_verified.json")["archive_sha256"]["routine"]
        paths["routine"]=nd
    return paths


def scale_for(shape,spacing):
    target=np.maximum(2,np.round(np.asarray(shape)*np.asarray(spacing)/SPACING).astype(int))
    return target/np.asarray(shape),(target-1)/(np.asarray(shape)-1)


def standardized(arr,factor,is_mask=False):
    if is_mask:
        return zoom(arr.astype(np.uint8),factor,order=0)
    return np.rint(zoom(np.clip(arr,-200,300),factor,order=1)).astype(np.int16)


def train_volume(case):
    dest=EXP/"mayo"/(case+".npz")
    receipt=dest.with_suffix(".json")
    if receipt.is_file():
        data=read(receipt)
        assert data["sha256"]==sha(dest)
        return data
    paths=view_paths(case)
    raw,fd,liver,im=load_low(case,"train")
    corrected=nib.load(paths["fidelity"])
    assert im.shape==corrected.shape and np.array_equal(im.affine,corrected.affine)
    spacing=np.asarray(im.header.get_zooms()[:3])
    ground,_=refs(case,im)
    xyz=np.where(liver)
    coordinates=np.array([[float(g["native_"+key]) for key in "xyz"] for g in ground])
    bounds=tuple(slice(max(0,int(min(p.min(),c.min()))-round(30/s)),
                       min(n,int(max(p.max(),c.max()))+round(30/s)+1))
                 for p,c,s,n in zip(xyz,coordinates.T,spacing,im.shape))
    factor,sc=scale_for([x.stop-x.start for x in bounds],spacing)
    data={a:standardized(arr[bounds],factor) for a,arr in (("low",raw),("founddiff",fd))}
    data["fidelity"]=standardized(np.asarray(corrected.dataobj[bounds],dtype=np.float32),factor)
    data["liver"]=standardized(liver[bounds],factor,True)
    points=[]
    start=np.array([b.start for b in bounds])
    unknown=[]
    for g,v in zip(ground,coordinates,strict=True):
        label=g["diagnosis"].lower()
        if label!="cancer (metastasis)" and not any(k in label for k in NEGATIVE):
            unknown.append(g["lesion"])
            continue
        radius=float(g["radius"]*min(g["sx"],g["sy"]))
        points.append(dict(lesion=g["lesion"],xyz=((v-start)*sc).tolist(),is_metastasis=label=="cancer (metastasis)",
            center_radius_mm=float(np.clip(.55*radius,2.4,4.5)),diagnosis=g["diagnosis"]))
    assert any(x["is_metastasis"] for x in points)
    temp=dest.with_suffix(".part")
    with temp.open("wb") as f:
        np.savez_compressed(f,**data)
    temp.replace(dest)
    stamp=dict(case=case,points=points,unknown_or_ambiguous_excluded=unknown,sha256=sha(dest),
       output_variants=list(TRAIN_ARMS),unlabeled_tumor_evidence_ignored=True,
       source_sha256={a:sha(f) for a,f in paths.items()})
    save(receipt,stamp)
    print(case,len(points),data["low"].shape,flush=True)
    return stamp


def prep():
    plan=setup()
    with ThreadPoolExecutor(max_workers=3) as pool:
        receipts=list(pool.map(train_volume,plan["mayo_train"]))
    write_rows(EXP/"results/Mayo适配监督.csv",[
        dict(case=r["case"],lesion=q["lesion"],kind="metastasis" if q["is_metastasis"] else "verified_non_malignant",
             diagnosis=q["diagnosis"],radius_mm=q["center_radius_mm"],weak_center_only=True)
        for r in receipts for q in r["points"]])
    save(EXP/"admin/mayo_ready.json",dict(cases=plan["mayo_train"],arms=list(TRAIN_ARMS)))


if __name__=="__main__":
    prep()

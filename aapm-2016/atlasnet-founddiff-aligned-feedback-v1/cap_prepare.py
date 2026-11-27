"""Make an audited, support-matched routine reference for each training control."""
from pathlib import Path
import argparse
import hashlib
import json

import nibabel as nib
import numpy as np
import torch

from branches import scope_edit
from official_roi import ORIGINAL, ROOT
from verify import locate, prior

CAP=ROOT/"cap"
TARGETS={"L067":"L067_4","L143":"L143_2"}


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def write_json(path,data):
    path.write_text(json.dumps(data,indent=2,ensure_ascii=False)+"\n")


def train_item(case):
    assert case in TARGETS
    old=prior.TRAIN_CASES
    try:
        prior.TRAIN_CASES=(case,)
        bank,_=prior.load_bank()
        refs=prior.reference_locations(case)
    finally:
        prior.TRAIN_CASES=old
    selected=next(r for r in refs if r["lesion"]==TARGETS[case])
    coords=np.array([float(selected["x"]),float(selected["y"]),selected["native_z"]])
    scales=np.array([float(selected["sx"]),float(selected["sy"]),2.0])
    item=min(bank["lesion_region"],key=lambda q:np.linalg.norm((np.asarray(q["xyz"])-coords)*scales))
    assert np.linalg.norm((np.asarray(item["xyz"])-coords)*scales)<4
    item["lesion_id"]=selected["lesion"]
    item["item_id"]="lesion_region/"+case+"/"+"/".join(str(x) for x in item["xyz"])
    return item


def background(case):
    base=ORIGINAL/"inputs"/"founddiff"/(case+".nii")
    assert sha(base)==json.loads(base.with_suffix(".json").read_text())["sha256"]
    return base


def save_edit(case,arm,item,edit,source=None):
    if source is None:
        source=background(case)
    src=nib.load(source)
    box,mask=locate(item,src.shape)
    rotation=edit.detach().cpu().numpy()[:,::-1,::-1].transpose(2,1,0)
    vol=src.get_fdata(dtype=np.float32)
    base_edit=vol[box].copy()
    assert rotation.shape==base_edit.shape
    vol[box]=rotation
    destination=CAP/"inputs"/arm
    destination.mkdir(parents=True,exist_ok=True)
    path=destination/(case+".nii")
    prior_probe_path=ROOT.parent/"atlasnet-founddiff-observer-audit-v1"/"inputs"/"routine_core"/(case+".nii")
    if arm=="reference" and case=="L143":
        assert np.array_equal(nib.load(prior_probe_path).get_fdata(dtype=np.float32),vol)
    hdr=src.header.copy()
    hdr.set_data_dtype(np.float32)
    temp=destination/(case+".partial.nii")
    nib.save(nib.Nifti1Image(vol,src.affine,hdr),temp)
    temp.replace(path)
    proof=dict(sha256=sha(path),source_sha256=sha(source),case=case,arm=arm,lesion=item["lesion_id"],
               roi=item["item_id"],support_xyz=[[s.start,s.stop] for s in box],
               changed_voxels=int(np.count_nonzero(rotation-base_edit)))
    write_json(path.with_suffix(".json"),proof)
    return proof


def prepare(case):
    torch.set_num_threads(4)
    item=train_item(case)
    ctx=prior.input_case(item,torch.device("cpu"))
    wanted=prior.central(ctx,item,"ref",slice(prior.Z_HALF-1,prior.Z_HALF+2))
    proof=save_edit(case,"reference",item,scope_edit(wanted,ctx,item))
    print(proof,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("case",choices=TARGETS)
    prepare(parser.parse_args().case)

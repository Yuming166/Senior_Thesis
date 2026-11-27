"""Apply a frozen arm using only low-dose CT and its automatic anatomy."""
import argparse
from pathlib import Path
from time import monotonic

import nibabel as nib
import numpy as np
import torch

from multi_common import EXP, protocol
from shared_blind import load_tiler
from shared_common import MODEL, OUT, cohorts, locate, read, sha
from shared_joint import write_ct
from verify import prior


@torch.inference_mode()
def run(case, arms):
    protocol()
    groups=cohorts()
    assert case in groups["validation"]
    native=locate(case)
    raw_path, fd_path = (native/(a+".nii") for a in ("low","founddiff"))
    fd_meta=read(fd_path.with_suffix(".json"))
    assert sha(fd_path)==fd_meta["sha256"] and sha(raw_path)==fd_meta["ld_sha256"]
    seg_path=OUT/"runs"/"founddiff"/case/"segmentation.nii.gz"
    seg_meta=read(seg_path.with_name("complete.json"))
    seg_hash=sha(seg_path)
    assert seg_hash==seg_meta["outputs_sha256"][seg_path.name] and seg_meta["source_sha256"]==fd_meta["sha256"]
    raw, fd, seg=(nib.load(f) for f in (raw_path,fd_path,seg_path))
    assert all(x.shape==fd.shape and np.allclose(x.affine,fd.affine) for x in (raw,seg))
    data=raw.get_fdata(dtype=np.float32)
    base=fd.get_fdata(dtype=np.float32)
    liver=np.isin(np.asanyarray(seg.dataobj),read(MODEL/"dataset.json")["labels"]["liver"])
    inputs=read(EXP/"admin/sampling_manifest.json")
    train_cases={r["case"] for r in inputs}
    assert train_cases<=set(groups["train"])
    sx,sy=map(float,fd.header.get_zooms()[:2])
    side=24+2*round(32/(sx+sy))
    tile=load_tiler().batched_pass
    torch.set_num_threads(4)
    device=torch.device("cuda")
    model=prior.Correction().to(device).eval()
    for arm in arms:
        meta=read(EXP/"admin"/(arm.removeprefix("multi_")+".json"))
        path=Path(meta["checkpoint"])
        assert sha(path)==meta["sha256"]
        dst=OUT/"inputs"/arm/(case+".nii")
        stamp=dst.with_suffix(".json")
        if stamp.is_file():
            assert meta["sha256"]==read(stamp)["weight_sha256"] and sha(dst)==read(stamp)["sha256"]
            continue
        state=torch.load(path,map_location=device,weights_only=True)
        assert state["update"]==meta["updates"]
        model.load_state_dict(state["model"])
        torch.cuda.synchronize()
        start=monotonic()
        out,modified,covered=tile(data,base,liver,model,side,device)
        torch.cuda.synchronize()
        assert covered==int(liver[:,:,1:-1].sum())
        write_ct(arm,case,out,fd,dict(weight_sha256=meta["sha256"],
            blind_low_dose_only=True,annotation_used_for_application=False,
            training_patients=sorted(train_cases),optimization_updates=meta["updates"],
            low_sha256=fd_meta["ld_sha256"],founddiff_sha256=fd_meta["sha256"],
            liver_sha256=seg_hash,modified_voxels=modified,liver_voxels_covered=covered,
            seconds=monotonic()-start))


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("case")
    p.add_argument("arms",nargs="+")
    a=p.parse_args()
    run(a.case,a.arms)

"""Run one deterministic whole-liver output for each frozen model and validation patient."""
import argparse
import importlib.util
from pathlib import Path
from time import monotonic

import nibabel as nib
import numpy as np
import torch

from shared_common import ARMS,BASE,MODEL,OUT,cohorts,locate,protocol,read,sha
from shared_joint import write_ct


def load_tiler():
    path=BASE/"atlasnet-founddiff-detection-sft-v1"/"apply.py"
    spec=importlib.util.spec_from_file_location("registered_full_liver_overlap",path)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@torch.inference_mode()
def apply_blind(case,ids):
    assert case in cohorts()["validation"] and case!="L229"
    import verify  # Load the existing study configuration before the general-purpose tiler.
    model_class=verify.prior.Correction
    tiler=load_tiler()
    d=locate(case)
    fd_path=d/"founddiff.nii"
    low_path=d/"low.nii"
    receipt=read(fd_path.with_suffix(".json"))
    assert sha(fd_path)==receipt["sha256"] and sha(low_path)==receipt["ld_sha256"]
    mask=OUT/"runs"/"founddiff"/case/"segmentation.nii.gz"
    proof=read(mask.with_name("complete.json"))
    assert sha(mask)==proof["outputs_sha256"][mask.name] and proof["source_sha256"]==receipt["sha256"]
    f=nib.load(fd_path)
    ld=nib.load(low_path)
    m=nib.load(mask)
    assert all(x.shape==f.shape and np.allclose(x.affine,f.affine,atol=1e-4,rtol=0) for x in (ld,m))
    data=ld.get_fdata(dtype=np.float32)
    base=f.get_fdata(dtype=np.float32)
    liver=np.isin(np.asanyarray(m.dataobj),read(MODEL/"dataset.json")["labels"]["liver"])
    assert liver.any()
    hx,hy=map(float,f.header.get_zooms()[:2])
    side=24+2*round(32/(hx+hy))
    device=torch.device("cuda")
    torch.set_num_threads(4)
    for key in ids:
        time_matched=key.startswith("fidelity_match_")
        arm="fidelity_time" if time_matched else key+"_300"
        stats=OUT/"inputs"/arm/(case+".json")
        model_file=OUT/"runs"/key/("time_matched.pt" if time_matched else "300.pt")
        checkpoint=sha(model_file)
        if stats.is_file():
            record=read(stats)
            assert checkpoint==record["checkpoint_sha256"]
            continue
        weights=torch.load(model_file,map_location=device,weights_only=True)
        expected=read(OUT/"admin/equal_time.json")[key.removeprefix("fidelity_match_")]["updates"] if time_matched else 300
        assert weights["update"]==expected
        model=model_class().to(device).eval()
        model.load_state_dict(weights["model"],strict=True)
        torch.cuda.synchronize()
        tick=monotonic()
        out,modified,covered=tiler.batched_pass(data,base,liver,model,side,device)
        torch.cuda.synchronize()
        seconds=monotonic()-tick
        assert covered==int(liver[:,:,1:-1].sum())
        write_ct(arm,case,out,f,dict(blind_inputs_only=True,training_patient="L229",
           checkpoint_sha256=checkpoint,optimization_updates=expected,source_low_sha256=receipt["ld_sha256"],
           source_founddiff_sha256=receipt["sha256"],automatic_liver_segmentation_sha256=sha(mask),
           covered_liver_voxels=covered,liver_voxels_total=int(liver.sum()),region_side_native=side,
           modified_voxels=modified,anatomy_gated_application_seconds=seconds,annotation_used_for_application=False))
        print(case,arm,"done",modified,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("case")
    p.add_argument("models",nargs="+")
    x=p.parse_args()
    protocol()
    apply_blind(x.case,x.models)

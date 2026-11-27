"""Recover continuous confidence for the existing Universal Model component candidates."""
import argparse
from fcntl import LOCK_EX, flock

import nibabel as nib
import numpy as np
from scipy import ndimage

from multi_common import EXP, protocol
from shared_common import BASE, OUT, cohorts, read, save, sha
from shared_independent import components
from shared_score import geometry, source


def run(cases, arms, skip_missing=False):
    protocol()
    assert set(cases) <= set(cohorts()["validation"])
    root = BASE/"detectors-v1"
    runner = root/"code/infer_universal.py"
    folder = EXP/"clip"
    def ready(case, arm):
        target=folder/arm/(case+".json")
        return target.is_file() and target.with_suffix(".nii.gz").is_file()

    pending = [(c,a) for c in cases for a in arms if not ready(c,a) and
               (not skip_missing or source(c,a,"validation")[0].is_file())]
    if not pending:
        return
    program = runner.read_text()
    start = "dst=root/'runs/clip_universal'/(src.stem+'.nii.gz')"
    stop = "tmp=dst.with_name(src.stem+'.partial.nii.gz')"
    assert program.count(start) == program.count(stop) == 1
    program = program.replace(start,"dst=output").replace(stop,
        "logits=np.full(shape,-100.,dtype=np.float32)\n"
        "    logits[box]=scores[0,1].numpy()\n"
        "    native_logits=resample_from_to(nib.Nifti1Image(logits,grid),original,order=1,cval=-100.)\n"
        "    capture(original,native,native_logits)\n"
        "    "+stop)
    env = {"__file__": str(runner), "__name__": "frozen_clip_score"}
    exec(compile(program,str(runner),"exec"),env)
    env["torch"].set_num_threads(4)
    model = env["load_model"]()
    model_hash = sha(root/"weights/clip_driven_universal_swin_unetr.pth")
    for case, arm in pending:
        target = folder/arm/(case+".json")
        target.parent.mkdir(parents=True,exist_ok=True)
        with target.with_suffix(".lock").open("a") as lock:
            flock(lock,LOCK_EX)
            if ready(case,arm):
                continue
            f,_ = source(case,arm,"validation")
            digest = sha(f)
            assert digest == read(f.resolve().with_suffix(".json"))["sha256"]
            env["output"] = target.with_suffix(".nii.gz")
            previous = OUT/"runs"/"independent"/arm/case/"native_mask.nii.gz"
            def capture(original, mask, logits):
                native = np.asanyarray(mask.dataobj) == 1
                if previous.is_file():
                    assert np.array_equal(native,np.asanyarray(nib.load(previous).dataobj) == 1)
                geo = geometry(case,original,"validation")
                points = components(native,case,geo,original.header.get_zooms())
                labels, count = ndimage.label(native,structure=np.ones((3,3,3),dtype=bool))
                scores = ndimage.maximum(np.asanyarray(logits.dataobj),labels,index=np.arange(1,count+1))
                assert len(points) == len(scores)
                for p, score in zip(points,scores,strict=True):
                    p["score"] = float(score)
                save(target,dict(case=case,arm=arm,weights_sha256=model_hash,input_sha256=digest,
                     existing_default_mask_matched=previous.is_file(),correction_location_used=False,candidates=points))
            env["capture"] = capture
            env["run"](model,f)
            assert ready(case,arm)
            print(case,arm,len(read(target)["candidates"]),flush=True)


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--cases",nargs="+",required=True)
    p.add_argument("--arms",nargs="+",required=True)
    p.add_argument("--skip-missing",action="store_true")
    x=p.parse_args()
    run(x.cases,x.arms,x.skip_missing)

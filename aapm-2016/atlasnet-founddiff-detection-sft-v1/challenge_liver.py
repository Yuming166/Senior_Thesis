"""Generate the same frozen liver mask on newly extracted low-dose scans."""
import os
from study import ROOT, BASE, LIVER, LD, HELD_CASES, CHALLENGE, digest, dump

assert CHALLENGE
os.environ.update(TOTALSEG_HOME_DIR=str(ROOT/"organ-config"),
    TOTALSEG_WEIGHTS_PATH=str(BASE/"detectors-v1/weights/models"),nnUNet_compile="False",
    OMP_NUM_THREADS="3", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="3", ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS="2")
import torch
from totalsegmentator.config import setup_totalseg, set_config_key
from totalsegmentator.python_api import totalsegmentator
import nibabel as nib
import numpy as np


def main():
    LIVER.mkdir(parents=True,exist_ok=True)
    torch.cuda.set_per_process_memory_fraction(.145)
    setup_totalseg()
    set_config_key("send_usage_stats",False)
    set_config_key("statistics_disclaimer_shown",True)
    for case in HELD_CASES:
        raw=LD/(case+".nii")
        path=LIVER/(case+".nii.gz")
        if path.exists():
            continue
        mask=totalsegmentator(raw,task="total",fastest=True,ml=True,device="gpu",quiet=True,
                              nr_thr_resamp=2,nr_thr_saving=1)
        organ=np.asanyarray(mask.dataobj)==5
        assert organ.sum()>1000
        assert nib.load(raw).shape==mask.shape and np.allclose(nib.load(raw).affine,mask.affine,atol=1e-3)
        temporary=LIVER/(case+".part.nii.gz")
        nib.save(nib.Nifti1Image(organ.astype(np.uint8),mask.affine),temporary)
        temporary.replace(path)
        dump(LIVER/(case+".json"),{"mask_sha256":digest(path),"low_dose_sha256":digest(raw),"label":5})
        print(case,int(organ.sum()),flush=True)


if __name__=="__main__":
    main()

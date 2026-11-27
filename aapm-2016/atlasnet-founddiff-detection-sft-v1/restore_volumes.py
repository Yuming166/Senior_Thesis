"""Apply the existing published FoundDiff checkpoint to each low-dose slice."""
import argparse
from pathlib import Path
from unittest.mock import patch

import nibabel as nib
import numpy as np
import torch

from study import LD, FOUNDDIFF, TRAIN_CASES, HELD_CASES, arm_volume, digest, dump, read, local_module


def save_native(data, origin, path):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp = path.with_name("volume.part.nii")
    out = nib.Nifti1Image(data,origin.affine,origin.header.copy())
    out.set_data_dtype(np.float32)
    for get,set_ in ((origin.get_qform,out.set_qform),(origin.get_sform,out.set_sform)):
        mat,code = get(coded=True)
        set_(mat,int(code))
    nib.save(out,tmp)
    result=nib.load(tmp)
    assert result.shape==origin.shape and np.array_equal(result.affine,origin.affine)
    assert np.isfinite(data).all()
    tmp.replace(path)


@torch.inference_mode()
def main():
    cli=argparse.ArgumentParser()
    cli.add_argument("cases",nargs="+",choices=TRAIN_CASES+HELD_CASES)
    args=cli.parse_args()
    torch.set_num_threads(4)
    restore=local_module("frozen_founddiff_v1",FOUNDDIFF/"restore.py")
    model,weight=restore.build(torch.device("cuda"))
    from src import DADiff
    with patch.object(DADiff,"tqdm",lambda seq,**_:seq):
        for case in args.cases:
            dst=arm_volume(case,"founddiff")
            qc=dst.with_suffix(".json")
            if qc.exists():
                assert digest(dst)==read(qc)["sha256"]
                continue
            source=nib.load(LD/(case+".nii"))
            ct=source.get_fdata(dtype=np.float32)
            geo=read(LD/(case+".json"))
            corrected=np.empty_like(ct)
            for z,instance in enumerate(geo["instance"]):
                p=ct[:,:,z]
                input=np.ascontiguousarray(np.clip((p.T+1000)/3000,0,1))
                torch.cuda.manual_seed(restore.SEED+int(case[1:])*10000+instance)
                pred=model.sample([torch.from_numpy(input[None,None]).cuda()],batch_size=1,last=True)[-1]
                actual=(pred[0,0].cpu().numpy().T*3000-1000).copy()
                outside=(p < -1000)|(p > 2000)
                actual[outside]=p[outside]
                corrected[:,:,z]=actual
                if (z+1)%50==0:
                    print(case,z+1,"/",len(geo["instance"]),flush=True)
            save_native(corrected,source,dst)
            dump(qc,dict(case=case,slices=ct.shape[-1],sha256=digest(dst),
                         ld_sha256=digest(LD/(case+".nii")), checkpoint_sha256=weight["ema_state_sha256"],
                         input_only="low-dose CT in native HU"))
            print(case,"complete",flush=True)


if __name__=="__main__":
    main()

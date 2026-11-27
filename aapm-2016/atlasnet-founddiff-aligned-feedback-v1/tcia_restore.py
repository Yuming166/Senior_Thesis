"""Apply the frozen FoundDiff model to the first locked TCIA training batch."""
import argparse
import hashlib
import json
from pathlib import Path
from importlib.util import module_from_spec, spec_from_file_location
from unittest.mock import patch

import nibabel as nib
import numpy as np
import pydicom
import torch

ROOT=Path(__file__).resolve().parent
BASE=ROOT.parent
STUDY=ROOT/"tcia"


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def read(path):
    return json.loads(path.read_text())


def frames(path,expected_uid,role="routine"):
    values=[]
    for file in (path/role).iterdir():
        item=pydicom.dcmread(file,stop_before_pixels=True,
                            specific_tags=["SeriesInstanceUID","ImagePositionPatient","InstanceNumber"])
        assert str(item.SeriesInstanceUID)==expected_uid
        values.append((float(item.ImagePositionPatient[-1]),int(item.InstanceNumber)))
    return sorted(values)


@torch.inference_mode()
def run(cases,locations=None):
    torch.set_num_threads(4)
    allowed=locations if locations is not None else read(STUDY/"admin/首批转移灶训练病例冻结.json")["cases"]
    assert set(cases)<=set(allowed)
    spec=spec_from_file_location("frozen_founddiff_tcia",BASE/"atlasnet-founddiff-four-v1"/"restore.py")
    restore=module_from_spec(spec)
    spec.loader.exec_module(restore)
    model,weight=restore.build(torch.device("cuda"))
    from src import DADiff
    with patch.object(DADiff,"tqdm",lambda seq,**_:seq):
        for case in cases:
            source=locations[case] if locations is not None else STUDY/"data"/"pilot"/case
            proof=read(source/"pair_verified.json")
            dst=source/"founddiff.nii"
            stamp=dst.with_suffix(".json")
            if stamp.exists():
                assert sha(dst)==read(stamp)["sha256"]
                continue
            low=source/"low.nii"
            assert sha(low)==proof["archive_sha256"]["low"]
            origin=nib.load(low)
            data=origin.get_fdata(dtype=np.float32)
            output=np.empty_like(data)
            position_role="low" if locations is not None else "routine"
            ordered=frames(source,proof["series_uids"][position_role]["uid"],position_role)
            for z,(_,instance) in enumerate(ordered):
                image=data[:,:,z]
                inputs=np.ascontiguousarray(np.clip((image.T+1000)/3000,0,1))
                torch.cuda.manual_seed(restore.SEED+int(case[1:])*10000+instance)
                mapped=model.sample([torch.from_numpy(inputs[None,None]).cuda()],batch_size=1,last=True)[-1]
                h=(mapped[0,0].cpu().numpy().T*3000-1000).copy()
                outside=(image < -1000)|(image > 2000)
                h[outside]=image[outside]
                output[:,:,z]=h
                if (z+1)%25==0:
                    print(case,z+1,"/",len(ordered),flush=True)
            assert np.isfinite(output).all()
            header=origin.header.copy()
            header.set_data_dtype(np.float32)
            tmp=source/"founddiff.partial.nii"
            nib.save(nib.Nifti1Image(output,origin.affine,header),tmp)
            tmp.replace(dst)
            assert np.array_equal(nib.load(dst).affine,origin.affine)
            value=dict(case=case,sha256=sha(dst),ld_sha256=sha(low),
                       checkpoint_sha256=weight["ema_state_sha256"],input_only="low-dose CT in native HU",
                       instance_metadata_source=position_role)
            stamp.write_text(json.dumps(value,indent=2)+"\n")
            print(case,"ready",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("cases",nargs="+")
    run(parser.parse_args().cases)

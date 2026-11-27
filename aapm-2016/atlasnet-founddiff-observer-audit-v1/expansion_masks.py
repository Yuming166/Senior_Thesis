"""Generate low-dose liver and vessel masks as anatomical sampling proxies."""
import os
from pathlib import Path
import nibabel as nib
import numpy as np
import torch

from study import ROOT,BASE,digest,dump,read,save

OUT=ROOT/"data-expansion"
os.environ.update(TOTALSEG_HOME_DIR=str(OUT/"totalseg-config"),
    TOTALSEG_WEIGHTS_PATH=str(BASE/"detectors-v1/weights/models"),nnUNet_compile="False",
    OMP_NUM_THREADS="3",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="3",ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS="2")
from totalsegmentator.config import setup_totalseg,set_config_key
from totalsegmentator.python_api import totalsegmentator


def main():
    torch.cuda.set_per_process_memory_fraction(0.16)
    setup_totalseg()
    set_config_key("send_usage_stats",False)
    set_config_key("statistics_disclaimer_shown",True)
    rows=[]
    for record in read(OUT/"下载与配对核验.json")["verified"]:
        case=record["case"]
        folder=OUT/"pilot"/case
        low=folder/"low.nii"
        ct=nib.load(low)
        assert digest(low)==record["archive_sha256"]["low"]
        samples={}
        for name,task,label,settings in (("liver","total",5,{"fastest":True}),("vessels","liver_vessels",1,{})):
            dst=folder/(name+".nii.gz")
            if not dst.exists():
                inf=totalsegmentator(low,task=task,ml=True,quiet=True,device="gpu",nr_thr_resamp=2,nr_thr_saving=1,**settings)
                assert inf.shape==ct.shape and np.allclose(inf.affine,ct.affine,atol=1e-3)
                mask=(np.asanyarray(inf.dataobj)==label).astype(np.uint8)
                assert mask.any()
                staging=dst.with_name(name+".part.nii.gz")
                nib.save(nib.Nifti1Image(mask,ct.affine),staging)
                staging.replace(dst)
            decoded=nib.load(dst)
            assert np.array_equal(decoded.affine,ct.affine) and decoded.shape==ct.shape
            samples[name]=np.asanyarray(decoded.dataobj)>0
        liver=samples["liver"]
        vessels=samples["vessels"]
        row=dict(case=case,liver_voxels=int(liver.sum()),in_liver_vessel_voxels=int((vessels&liver).sum()),
                 pathology_confirmed="pending official annotation linkage",
                 liver_sha256=digest(folder/"liver.nii.gz"),vessel_sha256=digest(folder/"vessels.nii.gz"))
        rows.append(row)
        print(case,row["liver_voxels"],row["in_liver_vessel_voxels"],flush=True)
    save(OUT/"肝脏与血管采样掩膜.csv",rows)


if __name__=="__main__":
    main()

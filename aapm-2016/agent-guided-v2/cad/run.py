"""Hold the full-volume liver-lesion CAD and acquisition outside the five slices fixed."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import time
HERE=Path(__file__).resolve().parent
STUDY=HERE.parent
parser=argparse.ArgumentParser()
parser.add_argument('gpu')
parser.add_argument('aliases', nargs='+')
parser.add_argument('--early', action='store_true')
args=parser.parse_args()
os.environ['CUDA_VISIBLE_DEVICES']=args.gpu
os.environ['TOTALSEG_HOME_DIR']=str(HERE/('config-'+args.gpu))
os.environ['TOTALSEG_WEIGHTS_PATH']=str(STUDY.parent/'detectors-v1/weights/models')
os.environ['nnUNet_compile']='False'
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[name]='2'
import nibabel as nib
import numpy as np
from scipy import ndimage
from totalsegmentator.config import setup_totalseg,set_config_key
from totalsegmentator.python_api import totalsegmentator
from shutil import copyfile

def atomic_json(path,data):
    temp=path.with_suffix('.partial')
    temp.write_text(json.dumps(data,ensure_ascii=False,indent=2))
    temp.replace(path)

def wait_file(path,seconds=300):
    deadline=time.monotonic()+seconds
    while not path.is_file():
        if time.monotonic()>deadline:raise RuntimeError(f'Missing {path}')
        time.sleep(2)
    return path

def run_case(alias):
    src=wait_file(STUDY/'model_input'/f'{alias}-full.nii.gz')
    packed=wait_file(STUDY/'model_input'/f'{alias}.npz')
    img=nib.load(src)
    volume=np.array(img.dataobj,dtype=np.float32)
    with np.load(packed) as archive:
        k=int(archive['center_index']);lo=archive['low']
    assert np.array_equal(volume[:,:,k-3:k+4].transpose(2,1,0),lo)
    audit=HERE/f'{alias}-audit.json'
    results=json.loads(audit.read_text()) if audit.is_file() else {}
    arms=['raw','baseline'] if args.early else ['raw','baseline','single','multi_strong','multi_review']
    for arm in arms:
        target=HERE/f'{alias}-{arm}.nii.gz'
        slab=lo[1:6] if arm=='raw' else np.load(wait_file(STUDY/'render'/f'{alias}-{arm}.npy'))
        assert slab.shape==(5,512,512) and np.isfinite(slab).all()
        digest=hashlib.sha256(np.ascontiguousarray(slab).tobytes()).hexdigest()
        if target.exists() and arm in results:
            assert digest==results[arm]['slab_sha256']
            continue
        other=next((a for a in results if results[a]['slab_sha256']==digest),None)
        if other is not None:
            source=HERE/f'{alias}-{other}.nii.gz'
            if target.exists(): assert target.read_bytes()==source.read_bytes()
            else: os.link(source,target)
        else:
            # Always transmit a float32 NIfTI with the same spacing, orientation and context.
            volume[:,:,k-2:k+3]=slab.transpose(2,1,0)
            header=img.header.copy();header.set_data_dtype(np.float32)
            changed=nib.Nifti1Image(volume,img.affine,header)
            partial=HERE/f'{alias}-{arm}.partial.nii.gz'
            print(alias,arm,'CAD starting',flush=True)
            totalsegmentator(changed,partial,task='liver_lesions',ml=True,device='gpu',nr_thr_resamp=2,nr_thr_saving=1,quiet=True)
            partial.replace(target)
        pred=nib.load(target)
        assert pred.shape==img.shape and np.allclose(pred.affine,img.affine,atol=1e-3)
        lab,cnt=ndimage.label(np.asarray(pred.dataobj[:,:,k])==1,structure=np.ones((3,3)))
        out=[]
        for cid in range(1,cnt+1):
            xi,yi=np.where(lab==cid)
            out.append(dict(x=float(xi.mean()),y=float(yi.mean()),area_px=len(xi)))
        results[arm]=dict(slab_sha256=digest,identical_input_to=other,components=out)
        atomic_json(audit,results)
        print(alias,arm,'done',cnt,flush=True)
if __name__=='__main__':
    setup_totalseg()
    set_config_key('send_usage_stats',False)
    set_config_key('statistics_disclaimer_shown',True)
    for alias in args.aliases:run_case(alias)

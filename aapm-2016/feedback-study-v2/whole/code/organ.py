import os,sys,time
from pathlib import Path
r=Path(__file__).resolve().parents[1];base=r.parents[1]/'detectors-v1'
os.environ.update(TOTALSEG_HOME_DIR=str(r/'config-organ'),TOTALSEG_WEIGHTS_PATH=str(base/'weights/models'),nnUNet_compile='False',OMP_NUM_THREADS='3',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='3',ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS='2')
import torch
from totalsegmentator.config import setup_totalseg,set_config_key
from totalsegmentator.python_api import totalsegmentator
import numpy as np,nibabel as ni
from scipy import ndimage as nd
def main():
 torch.cuda.set_per_process_memory_fraction(.145);setup_totalseg();set_config_key('send_usage_stats',False);set_config_key('statistics_disclaimer_shown',True)
 for p in sorted((base/'ct').glob('*.nii')):
  dst=r/'organ'/(p.stem+'.nii.gz')
  if dst.exists():continue
  print('start',p.stem,flush=True)
  im=totalsegmentator(p,task='total',fastest=True,ml=True,device='gpu',quiet=True,nr_thr_resamp=2,nr_thr_saving=1)
  mask=np.asarray(im.dataobj)==5;assert mask.sum()>1000
  orig=ni.load(p);assert im.shape==orig.shape and np.allclose(im.affine,orig.affine,atol=1e-3)
  tmp=dst.with_name(p.stem+'.partial.nii.gz');ni.save(ni.Nifti1Image(mask.astype('uint8'),im.affine),tmp);tmp.replace(dst)
  print('finish',p.stem,int(mask.sum()),flush=True)
if __name__=='__main__':main()

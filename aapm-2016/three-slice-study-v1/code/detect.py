import os,sys,time
from pathlib import Path
root=Path(__file__).resolve().parents[1]
orig=root.parent/'detectors-v1'
os.environ.update(TOTALSEG_HOME_DIR=str(root/'config'),TOTALSEG_WEIGHTS_PATH=str(orig/'weights/models'),nnUNet_compile='False',OMP_NUM_THREADS='8',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='8',ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS='4')
import torch
# Bound this local process' thread pool on a shared server.
set_threads=torch.set_num_threads
torch.set_num_threads=lambda n: set_threads(min(8,n))
from totalsegmentator.config import setup_totalseg,set_config_key
from totalsegmentator.python_api import totalsegmentator
def main():
    setup_totalseg();set_config_key('send_usage_stats',False);set_config_key('statistics_disclaimer_shown',True)
    mode=sys.argv[1] if len(sys.argv)>1 else 'fusion'
    src_dir=(root if mode=='fusion' else orig)/'ct'
    out=root/('runs' if mode=='fusion' else 'raw-runs')/'liver_lesions'
    out.mkdir(exist_ok=True,parents=True)
    for src in sorted(src_dir.glob('*.nii')):
        if len(sys.argv)>2 and src.stem not in sys.argv[2:]: continue
        if (out/(src.stem+'.nii.gz')).exists(): continue
        t=time.monotonic()
        print('start',mode,src.stem,flush=True)
        tmp=out/(src.stem+f'.{os.getpid()}.partial.nii.gz')
        totalsegmentator(src,tmp,task='liver_lesions',ml=True,device='cpu',nr_thr_resamp=2,nr_thr_saving=1,quiet=True)
        tmp.replace(out/(src.stem+'.nii.gz'));print('finished',src.stem,round(time.monotonic()-t,1),flush=True)
if __name__=='__main__':main()

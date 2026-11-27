from pathlib import Path
import os,sys,time
r=Path(__file__).resolve().parents[1];base=r.parent/'detectors-v1'
arm=sys.argv[1]
os.environ.update(TOTALSEG_HOME_DIR=str(r/('config-'+arm)),TOTALSEG_WEIGHTS_PATH=str(base/'weights/models'),nnUNet_compile='False',OMP_NUM_THREADS='3',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='3',ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS='3')
import torch
from totalsegmentator.config import setup_totalseg,set_config_key
from totalsegmentator.python_api import totalsegmentator
def main():
    torch.cuda.set_per_process_memory_fraction(.155)
    setup_totalseg();set_config_key('send_usage_stats',False);set_config_key('statistics_disclaimer_shown',True)
    path=r if arm=='fusion' else r/arm
    out=path/'runs/liver_lesions';out.mkdir(parents=True,exist_ok=True)
    cases=sys.argv[2:] or [p.stem for p in sorted((base/'ct').glob('*.nii'))]
    for case in cases:
        src=path/'ct'/f'{case}.nii'
        while not src.exists():time.sleep(2)
        dest=out/(case+'.nii.gz')
        if dest.exists():continue
        tmp=out/(case+f'.{os.getpid()}.partial.nii.gz')
        print('start',arm,case,flush=True);t=time.monotonic()
        totalsegmentator(src,tmp,task='liver_lesions',ml=True,device='gpu',nr_thr_resamp=2,nr_thr_saving=1,quiet=True)
        tmp.replace(dest)
        torch.cuda.empty_cache()
        print('finish',arm,case,round(time.monotonic()-t,1),round(torch.cuda.max_memory_allocated()/2**20),flush=True)
if __name__=='__main__':main()

"""Run the official model defaults on complete routine-dose volumes."""
import argparse
import os
import sys
from pathlib import Path

root = Path(__file__).resolve().parents[1]
os.environ['TOTALSEG_HOME_DIR'] = str(root/('runtime-config-'+sys.argv[1]))
os.environ['TOTALSEG_WEIGHTS_PATH'] = str(root/'weights/models')
os.environ['nnUNet_compile'] = 'False'
for name in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:
    os.environ[name] = '4'
from totalsegmentator.config import setup_totalseg, set_config_key
from totalsegmentator.python_api import totalsegmentator

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('task',choices=['liver_vessels','liver_lesions'])
    parser.add_argument('--cases',nargs='*')
    args=parser.parse_args()
    setup_totalseg()
    set_config_key('send_usage_stats',False)
    set_config_key('statistics_disclaimer_shown',True)
    for src in sorted((root/'ct').glob('*.nii')):
        if args.cases and src.stem not in args.cases:continue
        dst=root/'runs'/args.task/(src.stem+'.nii.gz')
        if dst.exists():continue
        tmp=dst.with_name(src.stem+'.partial.nii.gz')
        print('start',args.task,src.stem,flush=True)
        totalsegmentator(src,tmp,task=args.task,ml=True,device='gpu',nr_thr_resamp=2,nr_thr_saving=1,quiet=True)
        tmp.replace(dst)
        print('finished',args.task,src.stem,flush=True)
if __name__=='__main__':main()

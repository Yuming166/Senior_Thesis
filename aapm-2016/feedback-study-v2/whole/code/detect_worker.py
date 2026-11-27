from pathlib import Path
import os,sys,time,json
root=Path(__file__).resolve().parents[1];base=root.parents[1]/'detectors-v1'
wid=sys.argv[1]
os.environ.update(TOTALSEG_HOME_DIR=str(root/('config-reader-'+wid)),TOTALSEG_WEIGHTS_PATH=str(base/'weights/models'),nnUNet_compile='False',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='2',ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS='2')
import torch
from totalsegmentator.config import setup_totalseg,set_config_key
from totalsegmentator.python_api import totalsegmentator
def main():
 torch.cuda.set_per_process_memory_fraction(.16)
 setup_totalseg();set_config_key('send_usage_stats',False);set_config_key('statistics_disclaimer_shown',True)
 arms=os.environ.get('READ_ARMS','feedback,sham,random,first,best').split(','); cases=sorted(p.stem for p in (base/'ct').glob('L*.nii'));lk=root/'locks';lk.mkdir(exist_ok=True)
 exited=set();waited=0
 while True:
  pending=[];done=0
  for case in cases:
   for arm in arms:
    src=root/arm/'ct'/f'{case}.nii';d=root/arm/'pred';d.mkdir(exist_ok=True,parents=True);dest=d/f'{case}.nii.gz';lock=lk/(arm+'-'+case)
    if dest.is_file():done+=1;continue
    if src.is_file() and not lock.exists() and (arm,case) not in exited:pending.append((arm,case,src,dest,lock))
  if done==len(arms)*len(cases):break
  if not pending:
   time.sleep(3);waited+=1
   if waited>520 and exited:break
   continue
  arm,case,src,dest,lock=pending[0]
  if os.environ.get('WORK_DRAIN_FILE') and Path(os.environ['WORK_DRAIN_FILE']).exists():break
  try:lock.mkdir()
  except FileExistsError:continue
  waited=0; t=time.monotonic()
  try:
   free=torch.cuda.mem_get_info()[0]/2**20
   if free<2700:
    time.sleep(4);continue
   print('start',arm,case,time.strftime('%H:%M:%S'),flush=True)
   tmp=dest.with_name(case+'.'+wid+'.partial.nii.gz')
   totalsegmentator(src,tmp,task='liver_lesions',ml=True,device='gpu',nr_thr_resamp=2,nr_thr_saving=1,quiet=True)
   tmp.replace(dest);print('done',arm,case,round(time.monotonic()-t,1),flush=True)
  except Exception as e:
   import traceback;traceback.print_exc();print('error',arm,case,str(e)[:300],flush=True);exited.add((arm,case))
  finally:
   if lock.exists():lock.rmdir()
   torch.cuda.empty_cache()
if __name__=='__main__':main()

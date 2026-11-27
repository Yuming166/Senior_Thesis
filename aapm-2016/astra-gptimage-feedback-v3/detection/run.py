"""Schedule admitted full-volume runs. Keep GPU concurrency and native exports separately bounded."""
import csv
import datetime
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor


HERE=Path(__file__).resolve().parent
STUDY=HERE.parent
ARMS=('fb1','repeat1','fb2','repeat2')


def gpu_free(excluded):
    q=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.free,utilization.gpu',
                               '--format=csv,noheader,nounits'],text=True)
    choices=[]
    for idx,mem,load in csv.reader(q.splitlines()):
        idx,mem,load=int(idx),int(mem),int(load)
        if idx not in excluded and mem>=11000:
            choices.append((load // 10, -mem, idx))
    return min(choices)[2] if choices else None


def run_part(arm, gpu, device, step):
    f=HERE/arm/'native'/'L143'/'complete.json'
    if f.exists():
        return
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),PILOT_IMAGE_ARM=arm)
    with (HERE/arm/'inference.log').open('a') as log:
        subprocess.run([sys.executable,str(HERE/'atlas_native.py'),step,'L143','--device',device],
                       env=env,stdout=log,stderr=subprocess.STDOUT,check=True)


def main():
    waiting=set(ARMS)
    calculating={}
    saving={}
    done=set()
    with ThreadPoolExecutor(max_workers=2) as gp,ThreadPoolExecutor(max_workers=2) as cpu:
        while len(done)<len(ARMS):
            for a,(gpu,job) in list(calculating.items()):
                if job.done():
                    job.result()
                    del calculating[a]
                    saving[a]=cpu.submit(run_part,a,'','cpu','export')
                    print(a,'native export launched',flush=True)
            for a,job in list(saving.items()):
                if job.done():
                    job.result()
                    del saving[a]
                    done.add(a)
                    print(a,'native output committed',flush=True)
            for a in ARMS:
                if a not in waiting: continue
                source=STUDY/'reconstruction'/a
                qc_file=source/'qc.json'
                if not qc_file.exists(): continue
                if not json.loads(qc_file.read_text())['arm_pass']:
                    waiting.remove(a);done.add(a)
                    print(a,'QC failed, excluded',flush=True)
                    continue
                if len(calculating)>=2 or not (source/'ct/L143.nii').is_file(): continue
                gpu=gpu_free({g for g,job in calculating.values()})
                if gpu is None: continue
                (HERE/a).mkdir(exist_ok=True)
                waiting.remove(a)
                calculating[a]=(gpu,gp.submit(run_part,a,gpu,'cuda','infer'))
                print(a,'GPU inference',gpu,datetime.datetime.now().isoformat(),flush=True)
            if len(done)<len(ARMS): time.sleep(2)
    choice_path=STUDY/'selection'/'choices.json'
    print('All volumes resolved; waiting for contrast-only version selection to be committed.',flush=True)
    while not choice_path.is_file():
        time.sleep(2)
    subprocess.run([sys.executable,str(HERE/'score.py')],check=True)


if __name__=='__main__':
    main()

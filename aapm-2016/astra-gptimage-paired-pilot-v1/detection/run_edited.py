"""Infer only locally admitted raster-derived volumes with frozen AtlasNet."""
import argparse
import concurrent.futures
import json
import os
from pathlib import Path
import subprocess
import sys
import time

HERE=Path(__file__).resolve().parent
STUDY=HERE.parent
PID='L143'
ARMS=('direct','guided')


def select_gpu(excluded):
    query=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.free,utilization.gpu',
                                  '--format=csv,noheader,nounits'],text=True)
    options=[]
    for line in query.splitlines():
        idx,mem,load=map(int,line.split(','))
        if idx not in excluded and mem>=7000:
            options.append((load,-mem,idx))
    return min(options)[-1] if options else None


def worker(arm,gpu):
    env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), PILOT_IMAGE_ARM=arm)
    target=HERE/arm
    target.mkdir(exist_ok=True)
    receipt=target/'native'/PID/'complete.json'
    if receipt.exists():
        return
    with (target/'inference.log').open('a') as log:
        for action,dev in [('infer','cuda'),('export','cpu')]:
            subprocess.run([sys.executable,str(HERE/'atlas_native.py'),action,PID,'--device',dev],
                           env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    assert receipt.is_file()


def main():
    with concurrent.futures.ThreadPoolExecutor(2) as ex:
        sent={}
        completed=set()
        while len(completed)<2:
            active={gpu for arm,(gpu,task) in sent.items() if not task.done()}
            for arm in ARMS:
                if arm in completed: continue
                if arm in sent:
                    if sent[arm][1].done():
                        sent[arm][1].result()
                        completed.add(arm)
                        print(arm,'detector complete',flush=True)
                    continue
                base=STUDY/'reconstruction'/arm
                q=base/'qc.json'
                if not q.is_file(): continue
                qc=json.loads(q.read_bytes())
                if qc['arm_pass'] is not True:
                    completed.add(arm)
                    print(arm,'geometry QC fail, not scored',flush=True)
                    continue
                if not (base/'ct'/f'{PID}.nii').exists(): continue
                gpu=select_gpu(active)
                if gpu is not None:
                    active.add(gpu)
                    sent[arm]=(gpu,ex.submit(worker,arm,gpu))
                    print(arm,'started',gpu,flush=True)
            if len(completed)<2: time.sleep(4)
    while not (STUDY/'reconstruction/pair_qc.json').is_file(): time.sleep(2)
    if len(sent)==2:
        subprocess.run([sys.executable,str(HERE/'assess.py'),'all'],check=True)
    elif len(sent)==1:
        subprocess.run([sys.executable,str(HERE/'assess.py'),'admitted'],check=True)


if __name__=='__main__':
    main()

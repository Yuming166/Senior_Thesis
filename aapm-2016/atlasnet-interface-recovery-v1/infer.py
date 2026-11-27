"""Schedule the previously frozen inference/export steps on available GPUs."""
import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import os
import subprocess
import sys
import time

from common import ARMS,GPT,RUNS,ROOT,read,dump


def cards(already_used):
    props=subprocess.check_output(["nvidia-smi","--query-gpu=index,memory.free,utilization.gpu",
                  "--format=csv,noheader,nounits"],text=True)
    all_gpus=[tuple(map(int,r.split(","))) for r in props.splitlines()]
    return [n for n,free,_ in sorted(all_gpus,key=lambda p:(-(p[1]//4000),p[2],-p[1]))
            if n not in already_used and free>=8000]


def task(job,kind,card):
    alias,arm=job
    trial=RUNS/alias
    out=trial/"detection"/arm
    pid=read(trial/"inputs/manifest.json")["case"]
    out.mkdir(exist_ok=True,parents=True)
    if (out/"native"/pid/"complete.json").exists():
        return
    env=dict(os.environ,CUDA_VISIBLE_DEVICES="" if card is None else str(card))
    with (out/"atlas.log").open("a") as f:
        subprocess.run([sys.executable,"-u",str(ROOT/"atlas_native.py"),alias,arm,kind,pid,
                        "--device","cpu" if card is None else "cuda"],
                        env=env,stdout=f,stderr=subprocess.STDOUT,check=True)


def log(job,state):
    print(datetime.now().isoformat(timespec="seconds"),*job,state,flush=True)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("phase",choices=ARMS)
    p=ap.parse_args().phase
    aliases=read(GPT/"admin/anchors.json")
    jobs=[(i,a) for i in aliases for a in ARMS[p]]
    wait=deque(j for j in jobs if read(RUNS/j[0]/"reconstruction"/j[1]/"qc.json")["arm_pass"])
    invalid=[j for j in jobs if j not in wait]
    thinking,saving={},{}
    with ThreadPoolExecutor(max_workers=4) as g,ThreadPoolExecutor(max_workers=3) as c:
        while wait or thinking or saving:
            for j,(n,f) in list(thinking.items()):
                if f.done():
                    f.result()
                    del thinking[j]
                    saving[j]=c.submit(task,j,"export",None)
                    log(j,"native export")
            for j,f in list(saving.items()):
                if f.done():
                    f.result()
                    del saving[j]
                    log(j,"completed")
            for n in cards({n for n,_ in thinking.values()}):
                if not wait:break
                j=wait.popleft()
                thinking[j]=(n,g.submit(task,j,"infer",n))
                log(j,f"GPU {n}")
            if wait or thinking or saving:
                time.sleep(2)
    dump(ROOT/"admin"/(p+"_inference_done.json"),dict(count=len(jobs),failed_image_gates=invalid))


if __name__=="__main__":
    main()

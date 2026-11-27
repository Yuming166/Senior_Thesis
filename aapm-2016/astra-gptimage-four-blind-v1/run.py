"""Process each saved output once and hand valid native volumes to the frozen detector."""
from concurrent.futures import ThreadPoolExecutor
from collections import deque
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parent
RUNS=ROOT/"runs"
PLAN=json.loads((ROOT/"admin/plan.json").read_text())
SLOTS=[(a["id"],f"{method}{draw}") for a in PLAN for draw in (1,2) for method in ("direct","guided")]


def gpu_candidates(in_use):
    raw=subprocess.check_output(["nvidia-smi","--query-gpu=index,utilization.gpu,memory.free",
                                  "--format=csv,noheader,nounits"],text=True)
    candidates=[tuple(map(int,line.split(","))) for line in raw.splitlines()]
    return [idx for idx,_,vram in sorted(candidates,key=lambda p:(-(p[2]//4000),p[1],-p[2]))
            if idx not in in_use and vram>=8000]


def note(job,message):
    print(datetime.now().isoformat(timespec="seconds"),*job,message,flush=True)


def run_recon(job):
    alias,version=job
    folder=RUNS/alias/"reconstruction"/version
    qc=folder/"qc.json"
    if not qc.exists():
        result=subprocess.run([sys.executable,str(ROOT/"reconstruct.py"),alias,version],
                              capture_output=True,text=True)
        folder.mkdir(parents=True,exist_ok=True)
        (folder/"reconstruct.log").write_text(result.stdout+result.stderr)
        if result.returncode:
            if (result.stderr.endswith("ValueError: no body identified\n") or
                result.stderr.endswith("ValueError: too few body anchors\n")):
                qc.write_text(json.dumps({"arm_pass":False,"geometry_error":result.stderr.splitlines()[-1]})+"\n")
            else:
                raise RuntimeError(f"Reconstruction error for {job}: {result.stderr}")
    return json.loads(qc.read_text())["arm_pass"]


def run_stage(job,action,device):
    alias,version=job
    base=RUNS/alias
    trial=base/"detection"/version
    pid=json.loads((base/"inputs/source.json").read_text())["case"]
    if (trial/"native"/pid/"complete.json").is_file():
        return
    trial.mkdir(parents=True,exist_ok=True)
    env=dict(os.environ,CUDA_VISIBLE_DEVICES="" if device is None else str(device))
    with (trial/"atlas.log").open("a") as dest:
        subprocess.run([sys.executable,"-u",str(ROOT/"atlas_native.py"),alias,version,action,pid,
                        "--device","cpu" if device is None else "cuda"], env=env,
                       stdout=dest,stderr=subprocess.STDOUT,check=True)


def main():
    pending=set(SLOTS)
    ready=deque()
    preparing={}
    running={}
    exporting={}
    done=set()
    with ThreadPoolExecutor(max_workers=3) as geom, ThreadPoolExecutor(max_workers=4) as infer, ThreadPoolExecutor(max_workers=3) as export:
        while len(done)<len(SLOTS):
            for job,future in list(preparing.items()):
                if future.done():
                    del preparing[job]
                    if future.result():
                        note(job,"QC passed")
                        ready.append(job)
                    else:
                        note(job,"QC failed")
                        done.add(job)
            for job,(device,future) in list(running.items()):
                if future.done():
                    future.result()
                    del running[job]
                    note(job,"inferred, native export started")
                    exporting[job]=export.submit(run_stage,job,"export",None)
            for job,future in list(exporting.items()):
                if future.done():
                    future.result()
                    del exporting[job]
                    done.add(job)
                    note(job,"AtlasNet native outputs complete")
            for job in SLOTS:
                if job not in pending:
                    continue
                alias,version=job
                out=RUNS/alias/"outputs"
                if (out/(version+".unavailable.json")).is_file():
                    pending.remove(job)
                    done.add(job)
                    note(job,"permanent image-generation failure")
                elif (out/(version+".png")).is_file() and (out/(version+".json")).is_file():
                    pending.remove(job)
                    preparing[job]=geom.submit(run_recon,job)
            for dev in gpu_candidates({device for device,_ in running.values()}):
                if not ready or len(running)>=4:
                    break
                job=ready.popleft()
                note(job,f"AtlasNet started on GPU {dev}")
                running[job]=(dev,infer.submit(run_stage,job,"infer",dev))
            if len(done)<len(SLOTS):
                time.sleep(2)
    mark=ROOT/"admin/all_outputs_ready.json"
    tmp=mark.with_suffix(".part")
    tmp.write_text(json.dumps(dict(slots=len(SLOTS),completed=len(done)))+"\n")
    tmp.replace(mark)


if __name__=="__main__":
    main()

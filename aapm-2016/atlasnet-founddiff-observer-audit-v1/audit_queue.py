"""Queue whole-volume inference with separately scheduled native exports."""
from concurrent.futures import ThreadPoolExecutor
from argparse import ArgumentParser
import os
import fcntl
import subprocess
import sys
import time
from study import ROOT,TRAIN,input_path,output_path,read


def run(arm,case,stage,card=None):
    path=ROOT/"logs"/f"{arm}-{case}.log"
    env=dict(os.environ,CUDA_VISIBLE_DEVICES="" if card is None else str(card))
    with path.open("a") as log:
        subprocess.run([sys.executable,"-u",str(ROOT/"atlas_audit.py"),arm,case,stage,case,
                "--device","cpu" if card is None else "cuda"],env=env,stdout=log,stderr=subprocess.STDOUT,check=True)


def cards(occupied,minmemory=4450):
    s=subprocess.check_output(["nvidia-smi","--query-gpu=index,memory.free,utilization.gpu",
        "--format=csv,noheader,nounits"],text=True)
    rows=[tuple(map(int,v.split(","))) for v in s.splitlines()]
    return [i for i,m,u in sorted(rows,key=lambda p:(p[2],-p[1])) if i not in occupied and m>=minmemory]


def busy(case,arm):
    f=output_path(case,arm).parent/".stages"/(case+".infer.lock")
    if not f.exists():
        return False
    with f.open("a") as lock:
        try:
            fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
    return False


def main():
    ap=ArgumentParser()
    ap.add_argument("batch",choices=("baseline","fit"))
    ap.add_argument("--case",choices=TRAIN)
    args=ap.parse_args()
    (ROOT/"logs").mkdir(exist_ok=True)
    targets=(args.case,) if args.case else TRAIN if args.batch=="baseline" else tuple(read(ROOT/"fit/plan.json")["cases"])
    arms=("founddiff",) if args.batch=="baseline" else ("fit_fidelity","fit_task","routine_core")
    waiting=[(arm,case) for case in targets for arm in arms]
    active,pending={},{}
    retried=set()
    with ThreadPoolExecutor(max_workers=3) as gpu,ThreadPoolExecutor(max_workers=3) as host:
        while waiting or active or pending:
            for j,(card,task) in list(active.items()):
                if task.done():
                    del active[j]
                    try:
                        task.result()
                    except subprocess.CalledProcessError:
                        if j in retried or "out of memory" not in (ROOT/"logs"/f"{j[0]}-{j[1]}.log").read_text().lower():
                            raise
                        retried.add(j)
                        waiting.append(j)
                    else:
                        out=output_path(j[1],j[0])
                        if (out.parent/".stages"/(j[1]+".logits")/"metadata.json").exists():
                            pending[j]=host.submit(run,*j,"export")
                        elif not (out/"complete.json").is_file():
                            waiting.append(j)
            for j,t in list(pending.items()):
                if t.done():
                    t.result()
                    assert (output_path(j[1],j[0])/"complete.json").is_file()
                    del pending[j]
                    print(*j,"ready",flush=True)
            for j in list(waiting):
                arm,case=j
                now=output_path(case,arm)
                if (now/"complete.json").is_file():
                    waiting.remove(j)
                elif (now.parent/".stages"/(case+".logits")/"metadata.json").exists():
                    pending[j]=host.submit(run,*j,"export")
                    waiting.remove(j)
            for card in cards({k for k,_ in active.values()}):
                if len(active)==3:
                    break
                roomier=cards(set(),6300) if retried else []
                j=next((j for j in waiting if input_path(j[1],j[0]).with_suffix(".json").exists()
                       and (j not in retried or card in roomier) and not busy(j[1],j[0])),None)
                if j is None:
                    continue
                waiting.remove(j)
                active[j]=(card,gpu.submit(run,*j,"infer",card))
                print(*j,"gpu",card,flush=True)
            if waiting or active or pending:
                time.sleep(3)


if __name__=="__main__":
    main()

"""Run the frozen whole-volume inference on three prespecified challenge patients."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import os
import subprocess
import sys
import time

from study import ROOT, PROJECT, LD, HELD_CASES, CHALLENGE, arm_volume

GPU_ARMS=("raw","founddiff","fidelity","detection_sft","legacy")


def detect(case,arm,action,gpu):
    device="cpu" if gpu is None else "cuda"
    env=dict(os.environ,CUDA_VISIBLE_DEVICES="" if gpu is None else str(gpu))
    command=[sys.executable,"-u",str(PROJECT/"atlas.py"),arm,case,action,case,"--device",device]
    with (ROOT/"runs"/case/f"atlas-{arm}.log").open("a") as log:
        subprocess.run(command,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)


def derive_domain(case):
    env=dict(os.environ,CUDA_VISIBLE_DEVICES="")
    with (ROOT/"runs"/case/"atlas-domain_adapter.log").open("a") as log:
        subprocess.run([sys.executable,"-u",str(PROJECT/"domain_export.py"),case],env=env,
                       stdout=log,stderr=subprocess.STDOUT,check=True)
    with ThreadPoolExecutor(max_workers=2) as pool:
        tasks=[pool.submit(detect,case,a,"export",None) for a in ("founddiff","domain_adapter")]
        for task in tasks:
            task.result()


def available(active):
    result=subprocess.check_output(["nvidia-smi","--query-gpu=index,memory.free,utilization.gpu",
                                     "--format=csv,noheader,nounits"],text=True)
    cards=[tuple(map(int,line.split(","))) for line in result.splitlines()]
    return [idx for idx,free,util in sorted(cards,key=lambda r:(r[2]+(30 if r[1]<6500 else 0),-r[1]))
            if idx not in active and free>=4450]


def main():
    assert CHALLENGE
    for case in HELD_CASES:
        (ROOT/"runs"/case).mkdir(parents=True,exist_ok=True)
    waiting=[(case,arm) for arm in GPU_ARMS for case in HELD_CASES]
    active={}
    post={}
    with ThreadPoolExecutor(max_workers=3) as gpu,ThreadPoolExecutor(max_workers=3) as cpu:
        while waiting or active or post:
            for key,(card,f) in list(active.items()):
                if f.done():
                    f.result()
                    del active[key]
                    case,arm=key
                    post[key]=cpu.submit(derive_domain,case) if arm=="founddiff" else cpu.submit(detect,case,arm,"export",None)
                    print(*key,"native export",flush=True)
            for key,f in list(post.items()):
                if f.done():
                    f.result()
                    del post[key]
                    print(*key,"complete",flush=True)
            for key in list(waiting):
                case,arm=key
                home=ROOT/"runs"/case/"atlas"/arm
                if (home/case/"complete.json").exists():
                    assert arm!="founddiff" or (home.parent/"domain_adapter"/case/"complete.json").exists()
                    waiting.remove(key)
                elif (home/".stages"/(case+".logits")/"logits.npy").exists():
                    waiting.remove(key)
                    post[key]=cpu.submit(derive_domain,case) if arm=="founddiff" else cpu.submit(detect,case,arm,"export",None)
            for card in available({g for g,_ in active.values()}):
                if len(active)>=3:
                    break
                selected=None
                for key in waiting:
                    case,arm=key
                    path=LD/(case+".nii") if arm=="raw" else arm_volume(case,arm)
                    if path.with_suffix(".json").exists():
                        selected=key
                        break
                if selected is None:
                    break
                waiting.remove(selected)
                case,arm=selected
                active[selected]=(card,gpu.submit(detect,case,arm,"infer",card))
                print(case,arm,"GPU",card,flush=True)
            if waiting or active or post:
                time.sleep(3)


if __name__=="__main__":
    main()

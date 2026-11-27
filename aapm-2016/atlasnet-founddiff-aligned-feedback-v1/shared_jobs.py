"""Dispatch unchanged GPU inference, with independent native exports in CPU workers."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import os
import subprocess
import sys
from time import sleep,monotonic

from shared_common import ARMS,CHECKPOINTS,OUT,ROOT,cohorts,locate,read,protocol,save


def command(script,args,gpu,log):
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu) if gpu is not None else "")
    with (OUT/"logs"/log).open("ab") as f:
        subprocess.run([sys.executable,"-u",str(ROOT/script),*args],cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT,check=True)


def atlas(case,arm,phase,gpu):
    device="cuda" if phase=="infer" else "cpu"
    command("shared_atlas.py",[arm,phase,case,"--device",device],gpu if phase=="infer" else None,
            f"atlas-{case}-{arm}-{phase}.log")


def complete(case,arm):
    return (OUT/"runs"/arm/case/"complete.json").is_file()


def classify(pairs,gpu):
    with ThreadPoolExecutor(max_workers=5) as export_pool:
        running=[]
        for case,arm in pairs:
            if not complete(case,arm):
                atlas(case,arm,"infer",gpu)
                running.append(export_pool.submit(atlas,case,arm,"export",gpu))
        for x in running:
            x.result()


def fixed(gpu):
    jobs=[("L229",f"{arm}_{at}") for at in CHECKPOINTS for arm in ARMS if at or arm=="fidelity"]
    ready=[j for j in jobs if (OUT/"inputs"/j[1]/(j[0]+".json")).is_file()]
    classify(ready,gpu)


def baseline(gpu):
    cases=cohorts()["validation"]
    with ThreadPoolExecutor(max_workers=5) as exports:
        jobs=[]
        for start in range(0,len(cases),2):
            batch=list(cases[start:start+2])
            command("shared_restore_validation.py",batch,gpu,"validation-founddiff.log")
            for case in batch:
                if not complete(case,"founddiff"):
                    atlas(case,"founddiff","infer",gpu)
                    jobs.append(exports.submit(atlas,case,"founddiff","export",gpu))
        for f in jobs:
            f.result()


def validation(gpu,part):
    cases=list(cohorts()["validation"])[part::2]
    selected=read(OUT/"admin/equal_time.json")
    longest=max(selected,key=lambda k:selected[k]["requested_seconds"])
    keys=["fidelity_match_"+longest,"response","features"]
    limited=read(OUT/"admin/output_constraints.json")["globally_selected_mix"]
    if 0<limited<1:
        keys.append("constrained")
    endpoints=["fidelity_time","response_300","features_300"]
    if "constrained" in keys:
        endpoints.append("constrained_300")
    pending=cases.copy()
    deadline=monotonic()+26*60
    with ThreadPoolExecutor(max_workers=4) as exports:
        jobs=[]
        while pending:
            seen=[case for case in pending if complete(case,"founddiff")]
            if not seen:
                if monotonic()>deadline:
                    raise TimeoutError(pending)
                sleep(5)
                continue
            for case in seen:
                command("shared_blind.py",[case,*keys],gpu,"validation-blind-"+case+".log")
                for arm in endpoints:
                    if not complete(case,arm):
                        atlas(case,arm,"infer",gpu)
                        jobs.append(exports.submit(atlas,case,arm,"export",gpu))
                pending.remove(case)
        command("shared_independent.py",["--cases",*cases,"--arms","founddiff","fidelity_time","response_300","features_300"],
                gpu,f"validation-independent-{part}.log")
        for job in jobs:
            job.result()
    save(OUT/"admin"/f"validation_part{part}_done.json",
         dict(cases=cases,arms=endpoints,independent_complete=True))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("task",choices=("fixed","baseline","validation","classify"))
    p.add_argument("gpu",type=int)
    p.add_argument("rest",nargs="*")
    a=p.parse_args()
    protocol()
    if a.task=="fixed":
        fixed(a.gpu)
    elif a.task=="baseline":
        baseline(a.gpu)
    elif a.task=="classify":
        classify([(s.split("/")[0],s.split("/")[1]) for s in a.rest],a.gpu)
    else:
        validation(a.gpu,int(a.rest[0]))

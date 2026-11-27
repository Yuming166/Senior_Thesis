"""Run the signed detector end to end while overlapping independent CPU exports."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import os
import subprocess
import sys
import time

from official_roi import ROOT
from cap_prepare import CAP


def command(arm,phase,case,gpu):
    cmd=[sys.executable,"-u",str(ROOT/"cap_runner.py"),arm,phase,case,"--device","cuda" if phase=="infer" else "cpu"]
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu) if phase=="infer" else "")
    with (CAP/"logs"/f"{phase}-{case}-{arm}.log").open("ab") as output:
        subprocess.run(cmd,cwd=ROOT,env=env,stdout=output,stderr=subprocess.STDOUT,check=True)


def run(case,gpu):
    deadline=time.monotonic()+8*60
    cases=("fidelity","aligned","limited")
    while not all((CAP/"inputs"/arm/(case+".json")).is_file() for arm in cases):
        if time.monotonic()>=deadline:
            raise TimeoutError(f"{case}: missing training outputs")
        time.sleep(5)
    with ThreadPoolExecutor(max_workers=3) as pool:
        exports=[]
        for arm in cases:
            command(arm,"infer",case,gpu)
            exports.append(pool.submit(command,arm,"export",case,gpu))
        for done in exports:
            done.result()
    subprocess.run([sys.executable,"-u",str(ROOT/"cap_score.py"),case],cwd=ROOT,check=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("case")
    cli.add_argument("gpu",type=int)
    args=cli.parse_args()
    run(args.case,args.gpu)

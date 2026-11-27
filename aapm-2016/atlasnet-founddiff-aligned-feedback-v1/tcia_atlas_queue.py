"""Run paired-dose screening on the original whole-volume AtlasNet settings."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import os
import subprocess
import sys
import time

from tcia_index import STUDY
from official_roi import ROOT


def command(case,arm,phase,gpu):
    device="cuda" if phase=="infer" else "cpu"
    visible=str(gpu) if phase=="infer" else ""
    cmd=[sys.executable,"-u",str(ROOT/"tcia_atlas.py"),arm,phase,case,"--device",device]
    with (STUDY/"logs"/f"{case}-{arm}-{phase}.log").open("ab") as f:
        subprocess.run(cmd,env=dict(os.environ,CUDA_VISIBLE_DEVICES=visible),cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,check=True)


def run(cases,arms,gpu):
    with ThreadPoolExecutor(max_workers=4) as pool:
        jobs=[]
        for case in cases:
            for arm in arms:
                folder=STUDY/"data"/"pilot"/case
                path=folder/("founddiff.json" if arm=="founddiff" else "pair_verified.json")
                deadline=time.monotonic()+6*60
                while not path.is_file():
                    if time.monotonic()>=deadline:
                        raise TimeoutError(path)
                    time.sleep(5)
                command(case,arm,"infer",gpu)
                jobs.append(pool.submit(command,case,arm,"export",gpu))
        for job in jobs:
            job.result()


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("gpu",type=int)
    cli.add_argument("arm",choices=("founddiff","routine","scope"))
    cli.add_argument("cases",nargs="+")
    args=cli.parse_args()
    run(args.cases,[args.arm],args.gpu)

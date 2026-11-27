"""Run development readouts, with native exports overlapping the next GPU forward."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from time import monotonic, sleep

from multi_common import ARMS, EXP, protocol
from shared_common import cohorts, save
from shared_jobs import atlas, command, complete


def evaluate(gpu, part):
    protocol()
    cases=list(cohorts()["validation"])
    subset=cases[::2]+[cases[-1]] if part==0 else cases[1:-1:2]
    wait_until=monotonic()+55*60
    pending=list(ARMS)
    with ThreadPoolExecutor(max_workers=4) as exports:
        jobs=[]
        while pending:
            available=[arm for arm in pending if (EXP/"admin"/(arm.removeprefix("multi_")+".json")).is_file()]
            if not available:
                if monotonic()>wait_until:
                    raise TimeoutError(pending)
                sleep(5)
            for arm in available:
                for c in subset:
                    if complete(c,arm):
                        continue
                    command("multi_apply.py",[c,arm],gpu,f"multi-blind-{arm}-{c}.log")
                    atlas(c,arm,"infer",gpu)
                    jobs.append(exports.submit(atlas,c,arm,"export",gpu))
                pending.remove(arm)
        while jobs:
            jobs.pop(0).result()
    save(EXP/"admin"/f"atlas_part{part}.json",dict(cases=subset,arms=ARMS))
    command("multi_clip.py",["--cases",*subset,"--arms",*ARMS],
            gpu,f"multi-clip-part{part}.log")
    save(EXP/"admin"/f"clip_part{part}.json",dict(cases=subset,arms=ARMS))


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("gpu",type=int)
    p.add_argument("part",type=int,choices=(0,1))
    x=p.parse_args()
    evaluate(x.gpu,x.part)

"""Dispatch gate fitting, then paired validation through the signed observers."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from time import monotonic, sleep

from selective_folds import EXP, FOLDS, protocol
from shared_common import OUT, cohorts, save
from shared_jobs import atlas, command, complete


def prep():
    protocol()
    cases=[c for pair in FOLDS for c in pair]
    deadline=monotonic()+40*60
    with ThreadPoolExecutor(max_workers=3) as pool:
        jobs=[]
        while cases:
            ready=[c for c in cases if (EXP/"oof"/(c+".json")).is_file()]
            for c in ready:
                jobs.append(pool.submit(command,"selective_gate.py",["features",c],None,"selective-features-"+c+".log"))
                cases.remove(c)
            if cases:
                if monotonic()>deadline:
                    raise TimeoutError(cases)
                sleep(5)
        for j in jobs:
            j.result()
    command("selective_gate.py",["calibrate"],None,"selective-calibrate.log")


def test(gpu,part):
    protocol()
    cases=list(cohorts()["validation"])[part::2]
    deadline=monotonic()+45*60
    while not (EXP/"admin/locked_gate.json").is_file():
        if monotonic()>deadline:
            raise TimeoutError("gate")
        sleep(5)
    with ThreadPoolExecutor(max_workers=3) as pool:
        jobs=[]
        for c in cases:
            command("selective_gate.py",["apply",c],None,"selective-apply-"+c+".log")
            if not complete(c,"selective"):
                atlas(c,"selective","infer",gpu)
                jobs.append(pool.submit(atlas,c,"selective","export",gpu))
        for j in jobs:
            j.result()
    save(EXP/"admin"/f"atlas{part}.json",dict(cases=cases))
    command("multi_clip.py",["--cases",*cases,"--arms","selective"],gpu,f"selective-clip-{part}.log")
    save(EXP/"admin"/f"complete{part}.json",dict(cases=cases))


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=("prep","test"))
    p.add_argument("--gpu",type=int)
    p.add_argument("--part",type=int,choices=(0,1))
    a=p.parse_args()
    if a.stage=="prep":
        prep()
    else:
        assert a.gpu is not None and a.part is not None
        test(a.gpu,a.part)

"""Apply the frozen paired-dose screen to the remaining annotated training patients."""
import argparse
from concurrent.futures import ThreadPoolExecutor

from shared_common import OUT,locate,protocol,save
from shared_jobs import atlas,command,complete
from shared_training_screen import cases,sweep


def run(gpu,part):
    protocol()
    names=cases()[part::2]
    with ThreadPoolExecutor(max_workers=4) as pool:
        exports=[]
        for i in range(0,len(names),2):
            batch=names[i:i+2]
            command("shared_screen_restore.py",batch,gpu,f"training-doses-fd-{part}.log")
            for case in batch:
                for arm in ("founddiff","routine"):
                    if not complete(case,arm):
                        atlas(case,arm,"infer",gpu)
                        exports.append(pool.submit(atlas,case,arm,"export",gpu))
        for job in exports:
            job.result()
    save(OUT/"admin"/f"training_screen_part{part}.json",dict(eligible_cases=names,both_doses_executed=True))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("gpu",type=int)
    p.add_argument("part",type=int)
    a=p.parse_args()
    run(a.gpu,a.part)

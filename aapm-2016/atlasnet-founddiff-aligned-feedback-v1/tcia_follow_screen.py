"""Wait for the paired screen and test the first qualifying site in each training patient."""
from concurrent.futures import ThreadPoolExecutor
import time

from tcia_atlas_queue import command
from tcia_index import STUDY
from tcia_scope import reference,evaluate
from tcia_screen import screen

BATCH=("L229","L175","L071")


def follow():
    pending=list(BATCH)
    deadline=time.monotonic()+12*60
    def finish(case):
        command(case,"scope","export",3)
        evaluate(case)
    with ThreadPoolExecutor(max_workers=3) as pool:
        jobs=[]
        while pending:
            if time.monotonic()>deadline:
                raise TimeoutError(pending)
            for c in pending.copy():
                if not all((STUDY/"runs"/arm/c/"complete.json").is_file() for arm in ("routine","founddiff")):
                    continue
                screen(c)
                if reference(c):
                    command(c,"scope","infer",3)
                    jobs.append(pool.submit(finish,c))
                pending.remove(c)
            if pending:
                time.sleep(8)
        for job in jobs:
            job.result()


if __name__=="__main__":
    follow()

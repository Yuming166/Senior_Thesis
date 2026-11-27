from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import sleep
from evaluate import evaluate
from extract import collect, BASE
def run(t):
    seed,mode=t
    while not (BASE/'render'/seed/(mode+'.npy')).exists(): sleep(1)
    collect(seed,mode)
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=8) as pool:
        list(pool.map(run,[(seed,m) for seed in ('primary','repeat') for m in ('standard','uncoupled','joint','twin','wrong')]))
    evaluate()

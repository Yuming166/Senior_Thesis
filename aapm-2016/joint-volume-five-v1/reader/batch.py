from concurrent.futures import ProcessPoolExecutor
from time import sleep
from read_five import BASE, collect
from score import RUNS, main

def run_generated(args):
    seed,mode=args
    while not (BASE/'render'/seed/(mode+'.npy')).is_file():
        sleep(1)
    collect(seed,mode)

if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=6) as pool:
        list(pool.map(run_generated, [a for a in RUNS if a[0]!='fixed']))
    for m in ['raw','template']:
        collect('fixed',m)
    main()

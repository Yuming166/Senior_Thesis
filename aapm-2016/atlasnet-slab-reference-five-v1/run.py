"""Limit concurrent CUDA jobs and native exports, and release GPUs during export."""
from concurrent.futures import ThreadPoolExecutor
from collections import deque
from datetime import datetime
import os
import subprocess
import sys
import time

from common import ROOT, RUNS, TARGETS


def free_gpus(excluded):
    data = subprocess.check_output(["nvidia-smi", "--query-gpu=index,utilization.gpu,memory.free",
                                    "--format=csv,noheader,nounits"], text=True)
    cards = [tuple(map(int, row.split(","))) for row in data.splitlines()]
    return [idx for idx,_,free in sorted(cards, key=lambda r: (-(r[2]//4000), r[1], -r[2]))
            if idx not in excluded and free >= 8000]


def launch(target, action, card):
    path = RUNS / target / "detection"
    path.mkdir(exist_ok=True)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="" if card is None else str(card))
    use = "cpu" if card is None else "cuda"
    with (path / "inference.log").open("a") as log:
        subprocess.run([sys.executable, "-u", str(ROOT/"atlas_native.py"), target, action,
                        target.split("_")[0], "--device", use], stdout=log, stderr=subprocess.STDOUT,
                       env=env, check=True)


def status(target, explanation):
    print(datetime.now().isoformat(timespec="seconds"), target, explanation, flush=True)


def main():
    pending = deque(TARGETS)
    calculating = {}
    saving = {}
    with ThreadPoolExecutor(max_workers=2) as infer, ThreadPoolExecutor(max_workers=2) as export:
        while pending or calculating or saving:
            for target,(card,future) in list(calculating.items()):
                if future.done():
                    future.result()
                    del calculating[target]
                    status(target,"GPU inference finished, native export queued")
                    saving[target]=export.submit(launch,target,"export",None)
            for target,future in list(saving.items()):
                if future.done():
                    future.result()
                    del saving[target]
                    status(target,"native volume complete")
            for card in free_gpus({card for card,_ in calculating.values()}):
                if not pending or len(calculating)>=2:
                    break
                target=pending.popleft()
                status(target,f"GPU {card} inference started")
                calculating[target]=(card,infer.submit(launch,target,"infer",card))
            if pending or calculating or saving:
                time.sleep(3)
    print("All five exact replacements scored next.",flush=True)


if __name__ == "__main__":
    main()

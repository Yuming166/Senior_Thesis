"""Score the four FoundDiff arms with the archived whole-volume AtlasNet runner."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import os
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent


def cards():
    info = subprocess.check_output(["nvidia-smi", "--query-gpu=index,memory.free,utilization.gpu",
                                   "--format=csv,noheader,nounits"], text=True)
    stats = [tuple(map(int, row.split(","))) for row in info.splitlines()]
    return [index for index, free, _ in sorted(stats, key=lambda row: (row[2], -row[1])) if free >= 6350]


def run(alias, case, gpu):
    root = ROOT / "runs" / alias / "detection/founddiff"
    root.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu))
    if (root / "native" / case / "complete.json").exists():
        return
    args = [sys.executable, "-u", str(ROOT / "atlas_native.py"), alias, "founddiff"]
    with (root / "atlas.log").open("a") as log:
        subprocess.run([*args, "infer", case, "--device", "cuda"], check=True, env=env,
                       stdout=log, stderr=subprocess.STDOUT)
        print(alias, "frozen AtlasNet GPU inference complete", flush=True)
        subprocess.run([*args, "export", case], check=True,
                       env=dict(env, CUDA_VISIBLE_DEVICES=""), stdout=log, stderr=subprocess.STDOUT)
    assert (root / "native" / case / "complete.json").exists()
    print(alias, "verified native output exported", flush=True)


def main():
    plan = json.loads((ROOT / "admin/volumes_frozen.json").read_text())
    waiting = list(sorted(plan["aliases"]))
    active = {}
    with ThreadPoolExecutor(max_workers=2) as executor:
        while waiting or active:
            for gpu, task in list(active.items()):
                if task.done():
                    task.result()
                    del active[gpu]
            for gpu in cards():
                if not waiting or len(active) == 2:
                    break
                if gpu in active:
                    continue
                alias = waiting.pop(0)
                path = ROOT / "runs" / alias / "reconstruction/founddiff/qc.json"
                case = json.loads(path.read_text())["case"]
                print(alias, case, f"AtlasNet GPU {gpu}", flush=True)
                active[gpu] = executor.submit(run, alias, case, gpu)
            if waiting or active:
                time.sleep(4)


if __name__ == "__main__":
    main()

"""Run exact archived whole-volume inference and decouple CPU exports."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import os
import subprocess
import sys
import time
import json

ROOT = Path(__file__).resolve().parent


def cards(excluded, min_free=4450):
    raw = subprocess.check_output(["nvidia-smi", "--query-gpu=index,memory.free,utilization.gpu",
                                   "--format=csv,noheader,nounits"], text=True)
    stats = [tuple(map(int, row.split(","))) for row in raw.splitlines()]
    return [g for g, free, _ in sorted(stats, key=lambda p:(p[2], -p[1]))
            if free >= min_free and g not in excluded]


def fs(job):
    return ROOT / "runs" / job["alias"] / "detection" / job["arm"]


def run(job, stage, gpu=None):
    folder = fs(job)
    folder.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu) if gpu is not None else "")
    args = [sys.executable, "-u", str(ROOT / "atlas_native.py"), job["alias"], job["arm"],
            stage, job["case"], "--device", "cuda" if gpu is not None else "cpu"]
    with (folder / "atlas.log").open("a") as log:
        subprocess.run(args, check=True, env=env, stdout=log, stderr=subprocess.STDOUT)


def main():
    protocol = json.loads((ROOT / "admin/protocol.json").read_text())
    entries = protocol["settings"]
    # Interleave the two patients and put the development ROI test before later repetitions.
    waiting = sorted(entries, key=lambda key: (entries[key]["arm"] not in ("mix50", "r20_routine_inside", "r20_founddiff_inside"),
                  entries[key]["arm"], entries[key]["alias"]))
    exports, active, published = {}, {}, []
    issues, retry_on_roomier_card = [], set()
    with ThreadPoolExecutor(max_workers=3) as device, ThreadPoolExecutor(max_workers=3) as host:
        while waiting or active or exports:
            for key, (gpu, f) in list(active.items()):
                if f.done():
                    del active[key]
                    try:
                        f.result()
                    except subprocess.CalledProcessError as error:
                        log = (fs(entries[key]) / "atlas.log").read_text()
                        if key not in retry_on_roomier_card and "out of memory" in log.lower():
                            retry_on_roomier_card.add(key)
                            waiting.append(key)
                            print(key, "waiting for more memory before retry", flush=True)
                        else:
                            issues.append((key, "infer", error.returncode))
                            print(key, "inference failed", flush=True)
                    else:
                        exports[key] = host.submit(run, entries[key], "export")
                        print(key, "GPU complete, exporting", flush=True)
            for key, f in list(exports.items()):
                if f.done():
                    del exports[key]
                    try:
                        f.result()
                    except subprocess.CalledProcessError as error:
                        issues.append((key, "export", error.returncode))
                        print(key, "export failed", flush=True)
                    else:
                        assert (fs(entries[key]) / "native" / entries[key]["case"] / "complete.json").exists()
                        published.append(key)
                        print(key, "complete", len(published), "/", len(entries), flush=True)
            for key in list(waiting):
                e = entries[key]
                root = fs(e) / "native"
                if (root / e["case"] / "complete.json").exists():
                    waiting.remove(key)
                    published.append(key)
                elif (root / ".stages" / (e["case"] + ".logits") / "metadata.json").exists():
                    waiting.remove(key)
                    exports[key] = host.submit(run, e, "export")
            for gpu in cards({g for g, _ in active.values()}):
                if len(active) == 3:
                    break
                roomier = set(cards(set(), 6350)) if retry_on_roomier_card else set()
                key = next((k for k in waiting if (ROOT / "runs" / entries[k]["alias"] /
                    "reconstruction" / entries[k]["arm"] / "qc.json").exists()
                    and (k not in retry_on_roomier_card or gpu in roomier)), None)
                if key is None:
                    break
                waiting.remove(key)
                active[key] = (gpu, device.submit(run, entries[key], "infer", gpu))
                print(key, "running on GPU", gpu, flush=True)
            if waiting or active or exports:
                time.sleep(4)
    if issues:
        raise SystemExit(str(issues))


if __name__ == "__main__":
    main()

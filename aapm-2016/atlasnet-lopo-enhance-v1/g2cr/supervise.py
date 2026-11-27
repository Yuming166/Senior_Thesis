"""Distribute ten immutable folds fairly across at most two currently available cards."""
import concurrent.futures
import datetime
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time

ROOT = Path(__file__).resolve().parent
LOCKS = ROOT / 'worker-locks'
ORDER = ['L506', 'L067', 'L096', 'L109', 'L143', 'L192', 'L286', 'L291', 'L310', 'L333']
MUTEX = threading.Lock()
ACTIVE = set()
RETRY = {}
NATIVE_FAILED = set()


def available_gpus():
    p = subprocess.run(['nvidia-smi', '--query-gpu=index,memory.free', '--format=csv,noheader,nounits'],
                       check=True, text=True, capture_output=True)
    gpus = [tuple(map(int, line.split(','))) for line in p.stdout.splitlines() if line.strip()]
    return sorted(gpus, key=lambda x: -x[1])


def utc():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def available_folds():
    return [p for p in ORDER if not (ROOT / 'ct' / (p + '.json')).exists()]


def reserve():
    with MUTEX:
        cases = [p for p in available_folds() if p not in ACTIVE and RETRY.get(p, 0) < time.time()]
        if not cases:
            return None
        for gpu, free in available_gpus():
            if free < 7250 or RETRY.get(('gpu', gpu), 0) > time.time():
                continue
            lock = (LOCKS / f'gpu{gpu}.lock').open('a')
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                lock.close()
                continue
            patient = cases[0]
            ACTIVE.add(patient)
            return patient, gpu, free, lock
    return None


def work():
    while available_folds():
        try:
            lease = reserve()
        except (subprocess.SubprocessError, OSError) as exc:
            print(utc(), 'query failed', exc, flush=True)
            lease = None
        if not lease:
            time.sleep(25)
            continue
        patient, gpu, free, lock = lease
        try:
            logs = ROOT / 'folds' / patient
            logs.mkdir(parents=True, exist_ok=True)
            path = logs / 'run.log'
            use_native = free > 22600 and gpu not in NATIVE_FAILED
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), CUDNN_CONV_WSCAP_DBG='256',
                       OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='2', OMP_NUM_THREADS='2')
            cmd = [sys.executable, '-u', str(ROOT / 'run_fold.py'), patient]
            if use_native:
                cmd.extend(['--no-offload', '--gpu-memory-gib', '19'])
            print(utc(), 'start', patient, 'gpu', gpu, 'freeMiB', free, 'offload', not use_native, flush=True)
            with path.open('a') as log:
                start = path.stat().st_size
                result = subprocess.run(cmd, env=env, stdout=log, stderr=log, cwd=ROOT)
            print(utc(), 'exit', patient, gpu, result.returncode, flush=True)
            if result.returncode != 0:
                with path.open('rb') as reader:
                    reader.seek(max(start, path.stat().st_size-8000))
                    tail = reader.read().decode(errors='replace')
                with MUTEX:
                    if result.returncode == 75:
                        RETRY[patient] = time.time() + 60
                    elif 'OutOfMemoryError' in tail or 'out of memory' in tail.lower():
                        RETRY[('gpu', gpu)] = time.time() + 120
                        if use_native:
                            NATIVE_FAILED.add(gpu)
                    else:
                        RETRY[patient] = time.time() + 900
        finally:
            with MUTEX:
                ACTIVE.discard(patient)
            lock.close()


if __name__ == '__main__':
    LOCKS.mkdir(exist_ok=True)
    with (LOCKS / 'supervisor.lock').open('a') as owner:
        try:
            fcntl.flock(owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            sys.exit(0)
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            tasks = [pool.submit(work) for _ in range(2)]
            for task in tasks:
                task.result()

"""Resume interrupted inference jobs. All started subprocesses use the same existing per-volume locks."""
import fcntl
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from infer_queue import HERE, PREVIOUS, ARMS, TASKS, CASES, RUNS, atomic_json

PYTHON = str(PREVIOUS / '.venv/bin/python')
JOBS = {
    'gpu1': ['infer_queue.py','1','liver_lesions'],
    'gpu3': ['infer_queue.py','3','liver_vessels'],
    'gpu2': ['infer_queue.py','2','clip_universal'],
    'finalize': ['finalize.py','--wait']
}


def live(args):
    for p in Path('/proc').glob('[0-9]*/cmdline'):
        try:
            argv = [s.decode(errors='replace') for s in p.read_bytes().split(b'\0') if s]
            if len(argv) != len(args)+1 or argv[1:] != args:
                continue
            if (p.parent/'cwd').resolve() == HERE:
                return int(p.parent.name)
        except (OSError,RuntimeError):
            continue
    return None


def statuses():
    return {f'{arm}/{task}':sum((RUNS/arm/task/f'{case}.json').exists() for case in CASES)
            for arm in ARMS for task in TASKS}


def main():
    lock = (HERE/'monitor.lock').open('w')
    try:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:
        return
    previous = {}
    attempts = {}
    status = HERE/'monitor-status.json'
    while True:
        counts = statuses()
        full = (HERE/'results/scored_candidates.csv').is_file()
        if full:
            atomic_json(status, {'complete':True,'full_volume_counts':counts})
            return
        info = {}
        for name, args in JOBS.items():
            n = sum(counts.values()) if name == 'finalize' else sum(counts[f'{a}/{t}'] for t in args[2:] for a in ARMS)
            if name != 'finalize' and n == len(ARMS)*len(CASES)*len(args[2:]):
                info[name] = 'finished'
                continue
            if previous.get(name) != n:
                previous[name], attempts[name] = n, 0
            pid = live(args)
            if not pid and attempts[name] < 3:
                with (HERE/f'{name}.log').open('a') as log:
                    log.write(f'\nresume {time.strftime("%Y-%m-%dT%H:%M:%S%z")}\n')
                    log.flush()
                    child = subprocess.Popen([PYTHON, *args], cwd=HERE, stdout=log, stderr=subprocess.STDOUT,
                                             stdin=subprocess.DEVNULL,start_new_session=True)
                pid = child.pid
                attempts[name] += 1
            info[name] = pid or 'repeated errors; see log'
        atomic_json(status, {'complete':False,'full_volume_counts':counts,'processes':info,'time_local':time.strftime('%Y-%m-%dT%H:%M:%S%z')})
        time.sleep(8)

if __name__ == '__main__':
    main()

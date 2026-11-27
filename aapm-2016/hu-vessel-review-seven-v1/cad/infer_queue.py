"""Full-volume queue using the exact V3 input adapter and model calls."""
import argparse
import csv
import fcntl
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
STUDY, DATA = HERE.parent, HERE.parent.parent
V3 = DATA / 'hu-agent-paired-v3'
RUNS = HERE / 'runs'
ARMS = ('review',)
CONTOUR = DATA / 'hu-contour-seven-v2'
ORACLE = DATA / 'hu-oracle-seven-v1'


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


v3 = module('v3_inference', V3/'cad/infer_queue.py')
FIRST, PREVIOUS, CASES, TASKS = v3.FIRST, v3.PREVIOUS, v3.CASES, v3.TASKS
digest, atomic_json = v3.digest, v3.atomic_json
with (V3/'evaluation/逐病灶归因.csv').open(encoding='utf-8-sig') as f:
    selected = [r for r in csv.DictReader(f) if r['routine_recoverable'] == '1']
AFFECTED = {r['case'] for r in selected}
assert len(selected) == 7 and len(AFFECTED) == 4
DEVICE = {'liver_lesions':'1', 'clip_universal':'2', 'liver_vessels':'3'}


def official_ct(case, arm):
    return STUDY/'generator'/f'{case}-{arm}.nii.gz'


def symlink(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not dst.is_symlink():
        dst.symlink_to(src)
    assert dst.resolve(strict=True) == src.resolve(strict=True)


def model_input(case, arm):
    if case in AFFECTED:
        return v3.input_ct(case, arm)
    # The six remaining patients have unchanged image data. Confirm the actual
    # published file against the V3 published baseline before reusing anything.
    source = official_ct(case, arm)
    original = V3/'generator'/f'{case}-baseline.nii.gz'
    if not source.samefile(original):
        assert digest(source) == digest(original), (case, arm, source)
    old = V3/'cad/input/baseline'/f'{case}.nii'
    dst = HERE/'input'/arm/f'{case}.nii'
    dst.parent.mkdir(parents=True, exist_ok=True)
    with dst.with_suffix('.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        symlink(old, dst)
        symlink(old.with_suffix('.json'), dst.with_suffix('.json'))
    return dst


def try_reuse(case, arm, task, prepared):
    metadata = json.loads(prepared.with_suffix('.json').read_text())
    wanted = metadata['hu_float32_nifti_sha256']
    out = RUNS/arm/task
    out.mkdir(exist_ok=True, parents=True)
    audit = out/f'{case}.json'
    with (out/f'{case}.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if audit.exists():
            return True
        choices = [DATA/'hu-toporeview-seven-v2/cad/runs/review'/task, DATA/'hu-postreview-seven-v1/cad/runs/review'/task, V3/'cad/runs/baseline'/task]
        choices.extend(ORACLE/'cad/runs'/historical/task for historical in ('target_strong','target_weak','sham_strong','sham_weak'))
        choices.extend(CONTOUR/'cad/runs'/prior/task for prior in ('adaptive','old','uniform'))
        for candidate_dir in choices:
            source = candidate_dir/f'{case}.json'
            if not source.exists():
                continue
            known = json.loads(source.read_text())
            if known['input_nifti_sha256'] != wanted:
                continue
            mask = source.with_name(f'{case}.nii.gz')
            assert known['model'] == task and known['case'] == case and digest(mask) == known['mask_sha256']
            symlink(mask, out/mask.name)
            atomic_json(audit, dict(arm=arm, model=task, case=case, execution='reuse',
                                    input_nifti_sha256=wanted, mask_sha256=known['mask_sha256'],
                                    source_audit=str(source), source_mask=str(mask.resolve()),
                                    seconds=0, gpu=None, completed_local=time.strftime('%Y-%m-%dT%H:%M:%S%z')))
            print('reuse', task, case, arm, source, flush=True)
            return True
    return False


def next_jobs(tasks):
    for case in CASES:
        for arm in ARMS:
            if not (STUDY/'generator'/f'{case}-{arm}-qc.json').is_file() or not official_ct(case,arm).is_file():
                continue
            for task in tasks:
                if (RUNS/arm/task/f'{case}.json').is_file():
                    continue
                src = model_input(case, arm)
                if not try_reuse(case, arm, task, src):
                    yield task, case, arm


v3.HERE, v3.STUDY, v3.RUNS, v3.ARMS = HERE, STUDY, RUNS, ARMS
v3.source_file, v3.next_jobs = official_ct, next_jobs
if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('gpu')
    p.add_argument('task', choices=TASKS)
    a = p.parse_args()
    assert a.gpu == DEVICE[a.task]
    # Resolve identical historical inputs on the CPU; only start the model if there is new work.
    while True:
        if all((RUNS/arm/a.task/f'{case}.json').exists() for arm in ARMS for case in CASES):
            break
        job=next(next_jobs([a.task]),None)
        if job:
            import subprocess
            free=int(subprocess.check_output(['nvidia-smi','-i',a.gpu,'--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).strip())
            if free>=2600:
                v3.run(a.gpu,[a.task])
                break
        time.sleep(4)

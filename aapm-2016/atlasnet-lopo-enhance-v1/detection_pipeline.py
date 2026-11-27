"""Run frozen whole-volume inference and lesion scoring when held-out G²CR-FPN images arrive."""
import argparse
import csv
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import nibabel as nib
import numpy as np

from study_status import write_report

STUDY = Path(__file__).resolve().parent
DATA = STUDY.parent
G2 = STUDY / 'g2cr'
CT = G2 / 'ct'
INFER = G2 / 'atlasnet'
OUT = G2 / 'candidates'
ORIGINAL = DATA / 'atlasnet-ld-blind-v1'
RULES_PATH = ORIGINAL / 'candidates/rules.json'
RULES = json.loads(RULES_PATH.read_text())
CASES = RULES['cohort']
LOCK = json.loads((ORIGINAL / 'inference/settings.lock.json').read_text())
EXTRACT_PATH = ORIGINAL / 'candidates/extract.py'
ENV = {**os.environ, 'OPENBLAS_NUM_THREADS': '1', 'OMP_NUM_THREADS': '3', 'MKL_NUM_THREADS': '3'}
sys.dont_write_bytecode = True


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def load(path):
    return json.loads(path.read_bytes())


def verify(condition, error):
    if not condition:
        raise ValueError(error)


def atomic_bytes(path, content):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        tmp.write(content)
        name = tmp.name
    os.replace(name, path)


def save_json(path, value):
    atomic_bytes(path, (json.dumps(value, ensure_ascii=False, indent=2) + '\n').encode())


def new_volumes_ready(pid):
    return (CT / (pid + '.json')).is_file() and (CT / (pid + '.nii')).is_file()


def verify_oof(pid):
    info = load(CT / (pid + '.json'))
    verify(info['held_out'] == pid and sorted(info['train_patients']) == sorted(set(CASES) - {pid}),
           f'Invalid held-out training split for {pid}')
    verify(info['epochs'] == 200 and len(info['checkpoint_sha256']) == 64, f'Invalid training record for {pid}')
    volume = CT / (pid + '.nii')
    verify(info['volume_sha256'] == digest(volume), f'Enhanced volume changed for {pid}')
    fold = G2 / 'folds' / pid
    protocol = fold / 'protocol.json'
    verify(info['checkpoint_sha256'] == digest(fold / 'weights.pt') and
           info['protocol_sha256'] == digest(protocol), f'Fold provenance changed for {pid}')
    plan = load(protocol)
    verify(plan['train_patients'] == info['train_patients'] and plan['held_out'] == pid and
           plan['epochs'] == 200 and plan['batch_size'] == 16, f'Fold configuration mismatch for {pid}')
    verify(info['input_sha256'] == digest(DATA / 'detectors-v1/ct' / (pid + '.nii')), f'Low-dose input changed for {pid}')
    return info


def prepare_extractor():
    frozen = load(ORIGINAL / 'candidates/frozen.json')['files']
    verify(digest(EXTRACT_PATH) == frozen['extract.py'] and digest(RULES_PATH) == frozen['rules.json'],
           'Reference candidate extraction protocol changed')
    spec = importlib.util.spec_from_file_location('locked_extractor', EXTRACT_PATH)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def extract_case(ex, pid, info):
    volume = CT / (pid + '.nii')
    base = INFER / pid
    receipt = load(base / 'complete.json')
    verify(receipt['model_sha256']['fold_all/checkpoint_final.pth'] == LOCK['checkpoint_sha256']
           and receipt['source_sha256'] == info['volume_sha256'], f'Invalid inference provenance for {pid}')
    raw = nib.load(DATA / 'detectors-v1/ct' / (pid + '.nii'))
    ct = nib.load(volume)
    imgs = []
    for name in ['segmentation.nii.gz', 'liver_lesion_probability.nii.gz']:
        verify(digest(base / name) == receipt['outputs_sha256'][name], 'AtlasNet output checksum mismatch')
        imgs.append(nib.load(base / name))
    for image in [ct] + imgs:
        verify(image.shape == raw.shape and np.allclose(image.affine, raw.affine, atol=5e-4, rtol=0),
               f'Native grid changed for {pid}')
    slc = load(DATA / 'detectors-v1/ct' / (pid + '.json'))
    regions = load(ex.DATASET)['labels']
    seg, probability = (np.asanyarray(im.dataobj).T for im in imgs)
    verify(np.isfinite(probability).all() and 0 <= probability.min() <= probability.max() <= 1,
           'Invalid native probability')
    prim, _ = ex.extract_arrays(pid, seg, probability, ct.affine, slc, regions, RULES['primary_k'])
    verify(len(prim) == RULES['primary_k'], 'Missing candidates')
    save_json(OUT / (pid + '.json'), {
        'pid': pid, 'enhancement_manifest_sha256': digest(CT / (pid + '.json')),
        'atlasnet_receipt_sha256': digest(base / 'complete.json'), 'volume_sha256': info['volume_sha256'],
        'primary': prim,
    })


def gpu_with_room():
    reply = subprocess.check_output(['nvidia-smi', '--query-gpu=index,memory.free,utilization.gpu',
                                     '--format=csv,noheader,nounits'], text=True)
    opts = []
    for row in csv.reader(reply.splitlines()):
        index, free_mib, utilization = map(int, row)
        if free_mib >= 6600:
            opts.append((utilization, -free_mib, index))
    return min(opts)[-1] if opts else None


def run(args, log, env):
    with log.open('a', buffering=1) as out:
        subprocess.run([sys.executable, *map(str, args)], env=env, stdout=out,
                       stderr=subprocess.STDOUT, check=True)


def ensure_trainer():
    # This job and the standalone trainer share a file lock. Relaunch only after
    # a supervisor exits unexpectedly while held-out volumes are still missing.
    locks = G2 / 'worker-locks'
    locks.mkdir(exist_ok=True)
    with (locks / 'supervisor.lock').open('a') as probe:
        try:
            fcntl.flock(probe, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return
    with (G2 / 'supervisor.log').open('a') as log:
        subprocess.Popen(['nice','-n','10',sys.executable,'-u',str(G2/'supervise.py')],
                         cwd=G2, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)


def perform(wait):
    OUT.mkdir(parents=True, exist_ok=True)
    INFER.mkdir(exist_ok=True)
    ex = prepare_extractor()
    while True:
        write_report()
        if wait and not all(new_volumes_ready(pid) for pid in CASES):
            ensure_trainer()
        for pid in CASES:
            if (OUT / (pid + '.json')).exists() or not new_volumes_ready(pid):
                continue
            info = verify_oof(pid)
            log = INFER / (pid + '.log')
            if not (INFER / pid / 'complete.json').is_file():
                if not (INFER / '.stages' / (pid + '.logits')).is_dir():
                    gpu = gpu_with_room()
                    if gpu is None:
                        break
                    run([STUDY / 'infer_atlas.py', 'infer', pid, '--device', 'cuda'], log,
                        dict(ENV, CUDA_VISIBLE_DEVICES=str(gpu)))
                run([STUDY / 'infer_atlas.py', 'export', pid], log, ENV)
            extract_case(ex, pid, info)
            print('Frozen G²CR-FPN candidate set', pid, flush=True)
        if all((OUT / (pid + '.json')).is_file() for pid in CASES):
            records = [load(OUT / (pid + '.json')) for pid in CASES]
            for pid, r in zip(CASES, records):
                verify(pid == r['pid'] and r['enhancement_manifest_sha256'] == digest(CT / (pid + '.json'))
                       and r['atlasnet_receipt_sha256'] == digest(INFER / pid / 'complete.json'),
                       f'Inconsistent final cohort for {pid}')
            primary = OUT / 'primary.csv'
            atomic_bytes(primary, ex.csv_content([c for r in records for c in r['primary']]))
            save_json(OUT / 'frozen.json', {'cases': CASES, 'primary_sha256': digest(primary),
                     'candidate_extractor': digest(EXTRACT_PATH), 'atlasnet_checkpoint': LOCK['checkpoint_sha256'],
                     'case_receipts': {pid: digest(OUT / (pid + '.json')) for pid in CASES}})
            run([STUDY / 'compare_lesions.py', '--arm', 'g2cr=' + str(primary), '--out', STUDY / 'comparison'],
                G2 / 'comparison.log', ENV)
            write_report()
            return
        if not wait:
            return
        time.sleep(60)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--watch', action='store_true')
    args = ap.parse_args()
    with (G2 / 'detection.lock').open('a') as f:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        failures = 0
        while True:
            try:
                perform(args.watch)
                break
            except (OSError, subprocess.CalledProcessError) as error:
                failures += 1
                print(time.strftime('%Y-%m-%d %H:%M:%S'), repr(error), flush=True)
                if not args.watch:
                    raise
                time.sleep(min(600, 30 * failures))

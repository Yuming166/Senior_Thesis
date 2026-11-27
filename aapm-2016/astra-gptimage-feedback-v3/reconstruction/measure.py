"""Reapply the previous trial's exact image-only checks and summarize all attempts."""
import argparse
import csv
import hashlib
import importlib.util
import json
import time
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
V2 = STUDY.parent / 'astra-gptimage-contrast-v2' / 'reconstruction'
ARMS = ('fb1', 'fb2', 'repeat1', 'repeat2')
ORIGINALS = ('quant1', 'quant2')
CODE_LOCK = '513fe07ffaa7be76a81f47e6e5e94a0cff6a5e5c88b814ba1ead4bcedcdc87e5'


def init():
    script = V2 / 'process.py'
    assert hashlib.sha256(script.read_bytes()).hexdigest() == CODE_LOCK
    spec = importlib.util.spec_from_file_location('original_measurements', script)
    measure = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(measure)
    # This checks the original code, thresholds and original input manifest.
    engine = measure.engine()
    assert measure.sha(STUDY/'inputs/manifest.json') == measure.sha(V2.parent/'inputs/manifest.json')
    engine.HERE, engine.STUDY, engine.ARMS = HERE, STUDY, ARMS
    measure.HERE, measure.STUDY = HERE, STUDY
    return measure, engine


def read_rows(arm):
    folder = V2 if arm in ORIGINALS else HERE
    with (folder/arm/'contrast.csv').open(encoding='utf-8-sig') as handle:
        data = list(csv.DictReader(handle))
    for row in data:
        for key, value in row.items():
            if key == 'arm':
                continue
            if key == 'qc_pass':
                row[key] = value == 'True'
            elif key == 'instance' or key.endswith('_in_90_110'):
                row[key] = int(value)
            else:
                row[key] = float(value)
    return data


def report(measure):
    per_case, slices = [], []
    for arm in (*ORIGINALS, *ARMS):
        rows = read_rows(arm)
        assert len(rows) == 4 and [i['instance'] for i in rows] == [128, 129, 130, 131]
        summary = measure.summarize(rows)
        summary['paired_initial'] = 'quant' + arm[-1]
        center = np.array([r['display_output_center'] - r['display_source_center'] for r in rows])
        surround = np.array([r['display_output_ring'] - r['display_source_ring'] for r in rows])
        joint = (abs(center) <= 5) & (abs(surround) <= 5)
        summary.update(display_center_mae=float(abs(center).mean()),
                       display_ring_mae=float(abs(surround).mean()),
                       display_center_signed_mean=float(center.mean()),
                       display_ring_signed_mean=float(surround.mean()),
                       display_joint_within_5_count=int(joint.sum()),
                       display_joint_and_contrast_pass_count=int(sum(
                           j and r['display_in_90_110'] for j, r in zip(joint, rows, strict=True))))
        per_case.append(summary)
        slices.extend(rows)
    measure.write_table(HERE/'all_slices.csv', slices)
    measure.write_table(HERE/'all_renders.csv', per_case)


def monitor():
    measure, engine = init()
    identity = engine.process('identity', run_self_test=True)
    engine.save_json(HERE/'identity_check.json', {'pass': identity['arm_pass'],
                     'native_HU_restored_exactly': True, 'panels': len(identity['panels']),
                     'v2_code_sha256': CODE_LOCK, 'geometry_gates_sha256': engine.LOCK})
    remaining = list(ARMS)
    while remaining:
        for arm in remaining[:]:
            image = STUDY/'outputs'/f'{arm}.png'
            if not image.is_file():
                continue
            qc_file = HERE/arm/'qc.json'
            if qc_file.exists():
                qc = json.loads(qc_file.read_text())
                assert qc['edit_sha256'] == measure.sha(image)
            else:
                qc = engine.process(arm)
            rows = measure.contrast(arm, qc, engine)
            measure.write_table(HERE/arm/'contrast.csv', rows)
            print(arm, 'QC', qc['arm_pass'], 'display retention',
                  round(measure.summarize(rows)['display_mean_retention_pct'], 2), flush=True)
            remaining.remove(arm)
        if remaining:
            time.sleep(2)
    report(measure)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=['monitor', 'report'])
    if parser.parse_args().command == 'monitor':
        monitor()
    else:
        report(init()[0])

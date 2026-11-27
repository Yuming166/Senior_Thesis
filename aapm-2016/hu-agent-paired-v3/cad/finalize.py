"""Lock old-rule native-grid candidates, verify image correspondence and score with the frozen one-to-one matcher."""
import csv
import importlib.util
import json
import sys
import time
from pathlib import Path

import nibabel as nib
import numpy as np
from infer_queue import HERE, STUDY, DATA, PREVIOUS, FIRST, RUNS, CASES, ARMS, TASKS, official_ct, digest, atomic_json

RESULTS = HERE / 'results'
VIEW = HERE / 'frozen-layout'
SOURCE = DATA / 'detectors-full-v1' / 'code'
REFDIR = DATA / 'blind-astra-v1'
CASE_COUNT = 10
CHANNEL = {'liver_lesions': 1, 'liver_vessels': 2, 'clip_universal': 1}


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def read(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def write(path, rows):
    temp = path.with_suffix('.partial')
    with temp.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def link(src, dst):
    dst.parent.mkdir(exist_ok=True, parents=True)
    if not dst.is_symlink():
        dst.symlink_to(src)
    assert dst.resolve() == src.resolve()


def view():
    link(REFDIR / 'admin/mapping.json', VIEW / 'blind-astra-v1/admin/mapping.json')
    for arm in ARMS:
        root = VIEW / arm
        link(RUNS / arm, root / 'runs')
        for case in CASES:
            link(HERE / 'input' / arm / f'{case}.nii', root / 'ct' / f'{case}.nii')
            link(PREVIOUS / 'ct' / f'{case}.json', root / 'ct' / f'{case}.json')


def verify_frozen_inputs():
    rows = []
    for arm in ARMS:
        for case in CASES:
            supplied = official_ct(case, arm)
            standardized = HERE / 'input' / arm / f'{case}.nii'
            s = nib.load(supplied)
            s32 = nib.load(standardized)
            arr = np.asanyarray(s.dataobj)
            base = nib.load(PREVIOUS / 'ct' / f'{case}.nii')
            assert s.shape == base.shape == s32.shape
            assert np.array_equal(s.affine, s32.affine) and np.array_equal(s.affine, base.affine)
            assert s32.get_data_dtype() == np.float32 and s32.dataobj.slope == 1 and s32.dataobj.inter == 0
            assert np.array_equal(arr, np.asanyarray(s32.dataobj))
            if arm == 'baseline':
                old = nib.load(FIRST / f'{case}.nii')
                assert s.shape == old.shape and np.array_equal(s.affine, old.affine)
                assert np.array_equal(arr, np.asanyarray(old.dataobj))
            metadata = json.loads(standardized.with_suffix('.json').read_text())
            assert metadata['hu_float32_nifti_sha256'] == digest(standardized)
            for task in TASKS:
                info = json.loads((RUNS / arm / task / f'{case}.json').read_text())
                assert info['input_nifti_sha256'] == metadata['hu_float32_nifti_sha256']
                assert info['mask_sha256'] == digest(RUNS / arm / task / f'{case}.nii.gz')
            rows.append(dict(arm=arm, case=case, published_dtype=str(s.get_data_dtype()),
                             network_input_dtype='float32', geometry_identical=1, all_input_hu_equal=1,
                             historical_baseline_hu_equal=1 if arm == 'baseline' else '',
                             candidate_source_sha256=digest(supplied), network_input_sha256=metadata['hu_float32_nifti_sha256']))
    write(RESULTS/'input_identity.csv', rows)


def verify_earlier_lesion_run():
    rows = []
    old_dir = FIRST.parent / 'pred'
    for case in CASES:
        old, new = [np.asanyarray(nib.load(base / f'{case}.nii.gz').dataobj) for base in (old_dir, RUNS / 'baseline/liver_lesions')]
        rows.append(dict(case=case, voxel_label_disagreements=int(np.count_nonzero(old != new))))
    write(RESULTS/'baseline_replication.csv', rows)


def lock_candidates():
    mod = module('frozen_candidates', SOURCE/'candidates.py')
    view()
    lock = {}
    for arm in ARMS:
        mod.root = VIEW / arm
        for task in TASKS:
            path = RUNS / arm / task / 'candidates.csv'
            mod.main(task)
            h = digest(path)
            assert path.with_suffix('.sha256').read_text().strip() == h
            lock[f'{arm}/{task}'] = h
    atomic_json(HERE/'candidate_lock.json', lock)


def score():
    hashes = json.loads((HERE/'candidate_lock.json').read_text())
    plan = json.loads((SOURCE.parent/'protocol.json').read_text())
    ref_path = REFDIR/'results/reference.csv'
    assert digest(ref_path) == plan['primary_reference_hash']
    refs = read(ref_path)
    assert len(refs) == 31 and len({q['lesion'] for q in refs}) == 31
    sys.path.insert(0, str(REFDIR/'code'))
    matcher = module('frozen_match', REFDIR/'code/score.py').match
    summary, patients, lesions, scored = [], [], [], []
    for arm in ARMS:
        for task in TASKS:
            path = RUNS / arm / task / 'candidates.csv'
            assert digest(path) == hashes[f'{arm}/{task}']
            candidates = read(path)
            matches = matcher(candidates, refs, None)
            inverse = {v:k for k,v in matches.items()}
            assert len(inverse) == len(matches)
            for p in candidates:
                scored.append(dict(arm=arm, model=task, **p, matched_lesion=matches.get(p['candidate'],'')))
            met = [g for g in refs if g['diagnosis'] == 'Cancer (metastasis)']
            assert len(met) == 20
            tp = len(inverse)
            fp = len(candidates)-tp
            summary.append(dict(arm=arm, model=task, cases=CASE_COUNT, reference=len(refs), candidates=len(candidates),
                                tp=tp, fn=len(refs)-tp, fp=fp, fp_per_case=fp/CASE_COUNT,
                                metastases_tp=sum(g['lesion'] in inverse for g in met), metastases_total=len(met)))
            for case in CASES:
                subset = [g for g in refs if g['case'] == case]
                n = sum(p['case'] == case for p in candidates)
                true = sum(g['lesion'] in inverse for g in subset)
                patients.append(dict(arm=arm, model=task, case=case, reference=len(subset), candidates=n,
                                     tp=true, fn=len(subset)-true, fp=n-true))
                mask = np.asanyarray(nib.load(RUNS / arm / task / f'{case}.nii.gz').dataobj)
                zs = np.array(json.loads((PREVIOUS/'ct'/f'{case}.json').read_text())['z_mm'])
                for g in subset:
                    x,y = round(float(g['x'])),round(float(g['y']))
                    z = np.argmin(np.abs(zs-float(g['z_mm'])))
                    assert abs(zs[z]-float(g['z_mm'])) < .1
                    lesions.append(dict(arm=arm, model=task, case=case, lesion=g['lesion'], diagnosis=g['diagnosis'],
                                        detected=int(g['lesion'] in inverse),candidate=inverse.get(g['lesion'],''),
                                        mask_covers_reference_center=int(mask[x,y,z] == CHANNEL[task])))
    for name, rows in [('summary',summary),('per_patient',patients),('per_lesion',lesions),('scored_candidates',scored)]:
        write(RESULTS/f'{name}.csv', rows)
    assert len(patients) == 60 and len(lesions) == 186
    print('Scored',len(scored),'candidates; finished all 60 full-volume runs.', flush=True)


def ready():
    return all((RUNS / arm / task / f'{case}.json').exists() for arm in ARMS for task in TASKS for case in CASES) and all(official_ct(c,a).exists() for c in CASES for a in ARMS)

if __name__ == '__main__':
    if '--wait' in sys.argv:
        while not ready(): time.sleep(5)
    assert ready()
    RESULTS.mkdir(exist_ok=True)
    verify_frozen_inputs()
    verify_earlier_lesion_run()
    lock_candidates()
    score()

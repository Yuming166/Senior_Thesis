"""Audit every network input and mask before applying the frozen V3 scoring."""
import json
import fcntl
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
import time
import nibabel as nib
import numpy as np

from infer_queue import (HERE, STUDY, DATA, V3, PREVIOUS, CASES, TASKS, ARMS, AFFECTED,
                         RUNS, digest, atomic_json, module, selected, official_ct)

frozen = module('v3_scoring', V3/'cad/finalize.py')
read, write = frozen.read, frozen.write
RESULTS = HERE/'results'
SOURCE, REFDIR, CHANNEL, CASE_COUNT = frozen.SOURCE, frozen.REFDIR, frozen.CHANNEL, len(CASES)


def audit():
    inputs, executions = [], []
    for arm in ARMS:
        for case in CASES:
            supplied = official_ct(case, arm)
            network_path = HERE/'input'/arm/f'{case}.nii'
            source, actual = nib.load(supplied), nib.load(network_path)
            native = nib.load(PREVIOUS/'ct'/f'{case}.nii')
            assert actual.get_data_dtype() == np.float32 and actual.dataobj.slope == 1 and actual.dataobj.inter == 0
            assert source.shape == actual.shape == native.shape
            assert np.array_equal(source.affine, actual.affine) and np.array_equal(actual.affine, native.affine)
            assert np.array_equal(source.get_fdata(dtype=np.float32), np.asarray(actual.dataobj))
            sha = digest(network_path)
            source_sha = digest(supplied)
            meta = json.loads(network_path.with_suffix('.json').read_text())
            assert meta['hu_float32_nifti_sha256'] == sha
            if case in AFFECTED:
                assert meta['source_sha256'] == source_sha
            else:
                assert source_sha == digest(V3/'generator'/f'{case}-baseline.nii.gz')
            inputs.append(dict(arm=arm, case=case, source=str(supplied), candidate_source_sha256=source_sha,
                               network_input_sha256=sha, geometry_identical=1, all_input_hu_equal=1,
                               published_dtype=str(source.get_data_dtype()), network_input_dtype='float32',
                               unmodified_patient=int(case not in AFFECTED)))
            for task in TASKS:
                audit_path = RUNS/arm/task/f'{case}.json'
                info = json.loads(audit_path.read_text())
                assert info['input_nifti_sha256'] == sha
                mask = audit_path.with_name(f'{case}.nii.gz')
                assert info['mask_sha256'] == digest(mask)
                pred = nib.load(mask)
                assert pred.shape == actual.shape and np.allclose(pred.affine, actual.affine, atol=.001, rtol=0)
                executions.append(dict(arm=arm, model=task, case=case, execution=info.get('execution','inference'),
                                       gpu=info['gpu'], seconds=info['seconds'], input_nifti_sha256=sha,
                                       mask_sha256=info['mask_sha256'], source_mask=str(mask.resolve()),
                                       source_audit=info.get('source_audit', str(audit_path))))
    write(RESULTS/'input_identity.csv', inputs)
    write(RESULTS/'execution_provenance.csv', executions)
    return executions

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
    assert len(patients) == len(ARMS)*len(TASKS)*len(CASES)
    assert len(lesions) == len(ARMS)*len(TASKS)*len(refs)
    targets = {r['lesion'] for r in selected}
    write(RESULTS/'selected_per_lesion.csv', [r for r in lesions if r['lesion'] in targets])


def candidate_group(arm, task):
    folder = RUNS/arm/task
    manifest = folder/'candidate_inputs.json'
    with (folder/'candidate_group.lock').open('w') as guard:
        fcntl.flock(guard, fcntl.LOCK_EX)
        inputs = {c:json.loads((folder/f'{c}.json').read_text())['mask_sha256'] for c in CASES}
        for c,sha in inputs.items():
            assert digest(folder/f'{c}.nii.gz') == sha
        table = folder/'candidates.csv'
        if manifest.exists() and table.exists():
            previous = json.loads(manifest.read_text())
            if previous['input_masks'] == inputs and digest(table) == previous['candidates_sha256']:
                return f'{arm}/{task}', previous['candidates_sha256']
        mod = module('frozen_candidates_for_group', SOURCE/'candidates.py')
        mod.root = frozen.VIEW/arm
        mod.main(task)
        sha = digest(table)
        assert sha == table.with_suffix('.sha256').read_text().strip()
        atomic_json(manifest, dict(input_masks=inputs,candidates_sha256=sha))
        return f'{arm}/{task}', sha


def collect_candidates(wait):
    frozen.view()
    groups = [(arm, task) for arm in ARMS for task in TASKS]
    launched = {}
    with ProcessPoolExecutor(max_workers=3) as pool:
        while len(launched) < len(groups):
            for arm,task in groups:
                key = (arm, task)
                if key in launched:
                    if launched[key].done():
                        launched[key].result()
                    continue
                if all((RUNS/arm/task/f'{c}.json').exists() for c in CASES):
                    launched[key] = pool.submit(candidate_group, arm, task)
            if len(launched) < len(groups):
                if not wait:raise RuntimeError('Incomplete mask series')
                time.sleep(4)
        lock = dict(f.result() for f in launched.values())
    atomic_json(HERE/'candidate_lock.json', lock)


def verify_reused_candidates(executions):
    candidates = read(RESULTS/'scored_candidates.csv')
    patients = read(RESULTS/'per_patient.csv')
    checked = {}
    for row in executions:
        if row['execution'] != 'reuse':
            continue
        source = Path(row['source_audit'])
        source_study = source.parents[4]
        source_arm = source.parents[1].name
        srcdir = source_study/'cad/results'
        if srcdir not in checked:
            checked[srcdir] = (read(srcdir/'scored_candidates.csv'), read(srcdir/'per_patient.csv'))
        old, old_patients = checked[srcdir]
        case, arm, task = (row[k] for k in ('case', 'arm', 'model'))
        def pick(table, name):
            return [{k:v for k,v in r.items() if k != 'arm'} for r in table
                    if r['case'] == case and r['arm'] == name and r['model'] == task]
        assert pick(candidates, arm) == pick(old, source_arm), (arm, case, task, source)
        assert pick(patients, arm) == pick(old_patients, source_arm), (arm, case, task, source)


if __name__ == '__main__':
    hashes = json.loads((HERE/'frozen_source_hashes.json').read_text())['sha256']
    for path,sha in hashes.items():
        assert digest(Path(path)) == sha, path
    collect_candidates('--wait' in sys.argv)
    assert frozen.ready()
    RESULTS.mkdir(exist_ok=True)
    audits = audit()
    score()
    verify_reused_candidates(audits)
    new = sum(r['execution'] == 'inference' for r in audits)
    atomic_json(RESULTS/'verified.json', dict(completed_local=time.strftime('%Y-%m-%dT%H:%M:%S%z'),
                new_network_inferences=new, previous_or_identical_input_reuses=len(audits)-new,
                evaluated_case_model_arms=len(audits), candidate_lock_sha256=digest(HERE/'candidate_lock.json')))
    print('Finished score and correspondence checks.', flush=True)

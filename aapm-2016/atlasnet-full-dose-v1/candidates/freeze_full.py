"""Run the original locked candidate generator on native regular-dose AtlasNet maps."""
import argparse
import fcntl
import json
import time
from pathlib import Path

import nibabel as nib
import numpy as np

import extract as original

HERE = Path(__file__).resolve().parent
DATA = HERE.parent.parent
LOW = DATA / 'atlasnet-ld-blind-v1'
FULL_CT = DATA / 'detectors-full-v1/ct'
LOW_CT = DATA / 'detectors-v1/ct'


def read(path):
    return json.loads(path.read_bytes())


def require(condition, error):
    if not condition:
        raise ValueError(error)


def record_once(path, value):
    if path.exists():
        require(read(path) == value, f'Changed record: {path}')
    else:
        original.atomic_bytes(path, original.json_bytes(value))


def setup():
    original.CT = FULL_CT
    require(original.HERE == HERE and original.INFERENCE == HERE.parent / 'inference', 'Incorrect output source')
    lock = read(LOW/'candidates/frozen.json')['files']
    for name in ['extract.py', 'rules.json', 'code.sha256', 'rules.sha256']:
        require(original.digest(HERE/name) == lock[name], f'Locked rule file changed: {name}')
    rules = read(HERE/'rules.json')
    require(len(rules['cohort']) == 10 and rules['primary_k'] == 5, 'Unexpected original design')
    return rules['cohort'], rules['primary_k']


def verify_geometry(cohort):
    rows = []
    for pid in cohort:
        fd = FULL_CT / (pid+'.nii')
        ld = LOW_CT / (pid+'.nii')
        fi, li = nib.load(fd), nib.load(ld)
        fi_geo = read(fd.with_suffix('.json'))
        li_geo = read(ld.with_suffix('.json'))
        require(fi.shape == li.shape and np.array_equal(fi.affine, li.affine), f'Mismatched NIfTI geometry: {pid}')
        require(fi_geo == li_geo and fi_geo['case'] == pid and len(fi_geo['instance']) == fi.shape[2],
                f'Mismatched DICOM slice geometry: {pid}')
        zz = np.asarray(fi_geo['z_mm'])
        predicted = np.arange(fi.shape[2]) * fi.affine[2, 2] + fi.affine[2, 3]
        require(zz.shape == predicted.shape and np.allclose(zz, predicted, atol=5e-4, rtol=0),
                f'Sidecar z differs from NIfTI grid: {pid}')
        fdsha = original.digest(fd)
        ldsha = original.digest(ld)
        require(fdsha != ldsha, f'Identical source and comparison CT: {pid}')
        prev = read(LOW/'inference'/pid/'complete.json')
        require(prev['source_sha256'] == ldsha, f'Low-dose source changed since blind inference: {pid}')
        rows.append(dict(pid=pid, native_shape_xyz=list(fi.shape), axes=''.join(nib.aff2axcodes(fi.affine)),
                         slice_increment_mm=float(np.abs(np.diff(zz)).mean()),
                         max_z_error_mm=float(np.max(np.abs(zz-predicted))),
                         patient_grid_exactly_equal=True, sidecar_equal=True,
                         regular_dose_sha256=fdsha, low_dose_sha256=ldsha,
                         sidecar_sha256=original.digest(fd.with_suffix('.json'))))
    audit = {'slice_total':sum(r['native_shape_xyz'][2] for r in rows), 'cases':rows}
    record_once(HERE/'paired_geometry.json', audit)
    return {r['pid']:r['regular_dose_sha256'] for r in rows}


def verify_inference(pid, expected_input, model_hashes):
    root = original.INFERENCE / pid
    d = read(root/'complete.json')
    old = read(LOW/'inference'/pid/'complete.json')
    require(Path(d['source_file']).resolve() == (FULL_CT/(pid+'.nii')).resolve(), f'Wrong scan: {pid}')
    require(d['case'] == pid and d['source_sha256'] == expected_input, f'Wrong patient/input: {pid}')
    for key in ('checkpoint','model_sha256','configuration','trainer','model_spacing_zyx_mm','patch_size',
                'gaussian','tile_step_size','mirror_axes','mirror_ensemble_size','device','cuda_autocast',
                'logit_dtype','accumulation_device','cudnn_benchmark','lesion_channel_zero_based',
                'lesion_native_hard_label','native_shape_xyz','native_affine','native_spacing_xyz_mm'):
        require(d[key] == old[key], f'{pid}: mismatched paired inference configuration ({key})')
    require(d['model_sha256'] == model_hashes, f'{pid}: actual model weights, label definition or plans changed')
    require(d['native_affine_validated'] and d['hard_equals_probability_gt_0.5'], f'{pid}: native export failed checks')
    names = {'segmentation.nii.gz','liver_lesion_probability.nii.gz'}
    require(set(d['outputs_sha256']) == names, f'{pid}: missing output fingerprint')
    for name in names:
        require(original.digest(root/name) == d['outputs_sha256'][name], f'{pid}: output changed: {name}')
    return d


def run(watch):
    cohort, k = setup()
    (HERE/'cases').mkdir(exist_ok=True)
    model = original.DATASET.parent
    hashes = {name:original.digest(model/name) for name in ['fold_all/checkpoint_final.pth','dataset.json','plans.json']}
    require(hashes['fold_all/checkpoint_final.pth'] == read(LOW/'inference/settings.lock.json')['checkpoint_sha256'],
            'Frozen checkpoint changed')
    inputs = verify_geometry(cohort)
    previous_hashes = read(LOW/'candidates/frozen.json')['files']
    record_once(HERE/'protocol.json', dict(dose='regular', ct_root=str(FULL_CT),
                inference_root=str(original.INFERENCE), model_sha256=hashes, paired_geometry_sha256=original.digest(HERE/'paired_geometry.json'),
                original_rule_sha256=previous_hashes['rules.json'], original_extractor_sha256=previous_hashes['extract.py'],
                driver_sha256=original.digest(Path(__file__)), cohort=cohort, primary_k=k,
                matches_low_dose_geometry=True,
                generation='Per-case regular-dose label and native probability only. Reference lesions and low-dose candidates are not used.'))
    with (HERE/'.freeze.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        verified = {}
        while True:
            for pid in cohort:
                if pid not in verified and (original.INFERENCE/pid/'complete.json').is_file():
                    receipt = verify_inference(pid, inputs[pid], hashes)
                    original.freeze_case(pid,k)
                    record = read(HERE/'cases'/pid/'candidates.json')
                    require(record['input_sha256'][str(FULL_CT/(pid+'.nii'))] == receipt['source_sha256'],
                            f'{pid}: selected input fingerprint mismatch')
                    verified[pid] = {'inference_receipt_sha256':original.digest(original.INFERENCE/pid/'complete.json'),
                                     'case_candidates_sha256':original.digest(HERE/'cases'/pid/'candidates.json'),
                                     'hard_components':len(record['hard_all']), 'primary_count':len(record['primary'])}
            if len(verified) == len(cohort):
                record_once(HERE/'verified_inputs.json', {'source_protocol_sha256':original.digest(HERE/'protocol.json'),
                                                           'cases':verified})
                original.freeze_cohort(cohort,k)
                frozen = read(HERE/'frozen.json')
                require(frozen['cohort'] == cohort and frozen['primary_rows'] == k*len(cohort), 'Invalid cohort freeze')
                for name,expected in frozen['files'].items():
                    require(original.digest(HERE/name) == expected, f'Frozen cohort file changed: {name}')
                return
            if not watch:
                return
            time.sleep(4)


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--watch',action='store_true')
    run(p.parse_args().watch)

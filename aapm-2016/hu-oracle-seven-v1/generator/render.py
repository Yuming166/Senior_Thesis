"""Run the frozen, patient-held-out diffusion sampler and audit the exported native HU voxels."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import sys
import tempfile

sys.dont_write_bytecode = True
import nibabel as nib
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
DATA = HERE.parent.parent
PREVIOUS = DATA / 'hu-agent-paired-v3/generator'
SITES = HERE.parent / 'sites/sites.json'
sys.path.insert(0, str(PREVIOUS))
import paired

ARMS = ('target_strong', 'target_weak', 'sham_strong', 'sham_weak')
ACTION = {'strong': 'protect', 'weak': 'weak'}


def read_json(path):
    return json.loads(path.read_text())


def controls(rows, arm, shape):
    location, strength = arm.split('_')
    prefix = 'sham_' if location == 'sham' else ''
    active = []
    for original in rows:
        record = {key: original[key] for key in ('id', 'z', 'radius_mm', 'planes')}
        for axis in ('x', 'y'):
            record[axis] = float(original[prefix + axis])
        assert all(0 <= record[key] < length for key, length in zip(('x', 'y', 'z'), shape))
        assert record['radius_mm'] > 0 and sorted(record['planes']) == [-2, -1, 0, 1, 2]
        assert all(0 <= record['z'] + offset < shape[2] for offset in record['planes'])
        record['action'] = ACTION[strength]
        active.append(record)
    return active


def verify_previous():
    method_path = PREVIOUS / 'method-and-folds.json'
    method = read_json(method_path)
    for path, expected in method['source_code'].items():
        assert paired.sha(Path(path)) == expected, path
    audit = paired.weights_audit()
    assert method['patients'] == audit
    assert paired.ACTIONS == {'protect': (0.35, 8.0), 'weak': (0.5, 12.0)}
    return paired.sha(method_path), audit


def audit_volume(volume_path, baseline, ct, rows, paired_qc):
    vol = nib.load(volume_path)
    assert vol.shape == ct.shape and np.array_equal(vol.affine, ct.affine)
    assert vol.get_data_dtype() == baseline.dtype == np.dtype('int16')
    out = np.asarray(vol.dataobj)
    raw = np.asarray(ct.dataobj)
    spacing = ct.header.get_zooms()[:3]
    ix, iy = np.ogrid[:ct.shape[0], :ct.shape[1]]
    # Reconstruct the geometry independently on the original full-volume x,y axes.
    geometry = []
    for row in rows:
        dx = (ix - row['x']) * spacing[0]
        dy = (iy - row['y']) * spacing[1]
        disc = np.hypot(dx, dy) < row['radius_mm']
        geometry.append((row, disc, [row['z'] + dz for dz in row['planes']]))
    union_planes = sorted({z for _, _, planes in geometry for z in planes})
    assert union_planes == paired_qc['replayed_z'] and all(p['same_seed_baseline_replay_voxel_identical'] for p in paired_qc['per_plane'])
    per_site = []
    for row, disc, planes in geometry:
        x, y, z = (int(np.rint(row[key])) for key in ('x', 'y', 'z'))
        centers = {}
        all_abs = []
        changed_points = []
        for p in planes:
            centers[str(p)] = int(out[x, y, p]) - int(baseline[x, y, p])
            d = out[:, :, p].astype(np.int32) - baseline[:, :, p]
            all_abs.append(np.abs(d[disc]))
            cx, cy = np.nonzero(disc & (d != 0))
            if len(cx):
                changed_points.append(np.column_stack((cx, cy, np.full(cx.size, p))))
        changes = np.concatenate(all_abs)
        coords = np.vstack(changed_points) if changed_points else np.empty((0, 3))
        per_site.append({
            'id': row['id'], 'instruction_xyz': [row['x'], row['y'], row['z']],
            'instruction_world_ras_mm': nib.affines.apply_affine(ct.affine, [row[k] for k in ('x','y','z')]).tolist(),
            'radius_mm': row['radius_mm'], 'native_z': planes, 'nearest_center_voxel_xyz': [x, y, z],
            'center_ld_baseline_arm_hu': [int(raw[x,y,z]), int(baseline[x,y,z]), int(out[x,y,z])],
            'signed_center_delta_by_native_z_hu': centers, 'requested_disc_voxels': int(changes.size),
            'changed_voxels': int(coords.shape[0]), 'mean_abs_delta_hu_all_disc_voxels': float(changes.mean()),
            'max_abs_delta_hu': int(changes.max()),
            'changed_voxel_centroid_xyz': coords.mean(axis=0).tolist() if coords.size else None,
            'changed_voxel_extrema_xyz': [coords.min(axis=0).tolist(), coords.max(axis=0).tolist()] if coords.size else None,
            'max_changed_in_plane_distance_mm': float(np.max(np.hypot((coords[:,0]-row['x'])*spacing[0],(coords[:,1]-row['y'])*spacing[1]))) if coords.size else None,
        })
    changed_count = outside = offplane = 0
    for z in range(vol.shape[2]):
        changed = out[:, :, z] != baseline[:, :, z]
        count = int(np.count_nonzero(changed))
        changed_count += count
        if z not in union_planes:
            offplane += count
        else:
            union = np.logical_or.reduce([disc for _, disc, planes in geometry if z in planes])
            outside += int(np.count_nonzero(changed & ~union))
    assert outside + offplane == 0 and changed_count == paired_qc['changed_voxels']
    return {'full_volume_voxels_compared': int(out.size), 'changed_outside_all_requested_z': offplane,
            'changed_outside_requested_radial_masks_on_requested_z': outside, 'sites': per_site}


def publish_case(case, case_rows, arm, sites_hash, method_hash, fold, net, device, ct, baseline, original):
    path = HERE / f'{case}-{arm}.nii.gz'
    qpath = HERE / f'{case}-{arm}-qc.json'
    rows = controls(case_rows, arm, ct.shape)
    baseline_sha = original['output_sha256']
    if qpath.is_file():
        old = read_json(qpath)
        assert old['control_sha256'] == sites_hash and old['method_sha256'] == method_hash and old['arm'] == arm
        assert old['baseline_sha256'] == baseline_sha and old['output_sha256'] == paired.sha(path)
        return old
    original_path = PREVIOUS / f'{case}-baseline.nii.gz'
    common = {'case':case,'arm':arm,'intensity_unit':'HU','dtype':'int16','native_voxel_coordinates':'x,y,z; zero based',
              'shape_xyz':ct.shape,'spacing_xyz_mm':[float(i) for i in ct.header.get_zooms()[:3]],
              'affine_xyz_to_world_ras_mm':ct.affine.tolist(),'baseline_sha256':baseline_sha,
              'method_sha256':method_hash,'control_sha256':sites_hash,'device':str(device),
              'baseline_path':str(original_path),'output':str(path),'checkpoint_sha256':fold['sha256']}
    if not rows:
        temp = path.with_name(path.name + '.partial')
        if temp.is_symlink():
            temp.unlink()
        temp.symlink_to(original_path)
        os.replace(temp, path)
        assert os.path.samefile(path, original_path)
        common.update({'storage':'symbolic link to original no-guidance baseline','actions':0,'changed_voxels':0,
                       'changed_voxels_outside_control_support':0,'max_abs_delta_hu':0,'mean_abs_delta_on_support_hu':None,
                       'same_file_as_baseline':True,'output_sha256':baseline_sha,'sites':[],
                       'full_volume_voxels_compared_by_file_identity':int(np.prod(ct.shape)),
                       'changed_outside_all_requested_z':0,'changed_outside_requested_radial_masks_on_requested_z':0,
                       'voxels_moving_away_or_past_raw_ld':0,'voxels_exceeding_grid_tier_hu_limit':0})
    else:
        # The original engine takes its two input baselines and writes its result in paired.OUT.
        # Only redirect that directory in this process. The sampler code and old files stay immutable.
        with tempfile.TemporaryDirectory(dir=HERE, prefix=f'.{case}-{arm}-') as tmp:
            scratch = Path(tmp)
            for suffix in ('baseline.nii.gz', 'baseline-qc.json'):
                (scratch / f'{case}-{suffix}').symlink_to(PREVIOUS / f'{case}-{suffix}')
            old_out = paired.OUT
            try:
                paired.OUT = scratch
                paired.guided(case, rows, sites_hash, net, device, method_hash, fold)
            finally:
                paired.OUT = old_out
            qc = read_json(scratch / f'{case}-guided-qc.json')
            result = scratch / f'{case}-guided.nii.gz'
            extra = audit_volume(result, baseline, ct, rows, qc)
            assert qc['baseline_sha256']==baseline_sha and qc['output_sha256']==paired.sha(result)
            common.update(qc, **extra)
            common['storage'] = 'generated NIfTI'
            os.replace(result, path)
    paired.save_json(qpath, common)
    print(f"PUBLISHED {case} {arm}: {common['changed_voxels']} changed, max {common['max_abs_delta_hu']} HU", flush=True)
    return common


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--check-entry', action='store_true', help='verify immutable method and folds without requiring final site list')
    args = p.parse_args()
    method_hash, folds = verify_previous()
    if args.check_entry:
        print('Source files, 2 patient-held-out checkpoints, all 10 patient folds, and action bounds match the frozen generator.')
        return
    with (HERE / 'render.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        sites = read_json(SITES)['cases']
        assert set(sites) <= set(paired.CASES)
        assert sum(map(len,sites.values())) == 7
        sites_hash = paired.sha(SITES)
        device = torch.device(args.device)
        torch.set_num_threads(3)
        torch.set_float32_matmul_precision('high')
        torch.backends.cudnn.benchmark = False
        if device.type == 'cuda':
            torch.cuda.set_per_process_memory_fraction(.055, device)
        manifests = []
        for case in sorted(paired.CASES, key=lambda c: (not bool(sites.get(c)),c)):
            source = PREVIOUS / f'{case}-baseline.nii.gz'
            original = read_json(PREVIOUS / f'{case}-baseline-qc.json')
            assert (original['method_sha256'],original['checkpoint_sha256'],original['output_sha256']) == (method_hash,folds[case]['sha256'],paired.sha(source))
            raw_path = paired.CT / f'{case}.nii'
            mask_path = paired.OLD / 'organ' / f'{case}.nii.gz'
            assert paired.sha(raw_path) == original['input_sha256'] and paired.sha(mask_path) == original['liver_mask_sha256']
            raw_ct = nib.load(raw_path)
            base_ct = nib.load(source)
            assert np.array_equal(base_ct.affine,raw_ct.affine) and base_ct.shape == raw_ct.shape
            assert base_ct.get_data_dtype() == raw_ct.get_data_dtype() == np.dtype('int16')
            case_rows = sites.get(case, [])
            net = paired.strong.load_for(case,device) if case_rows else None
            baseline = np.asarray(base_ct.dataobj) if case_rows else None
            for arm in ARMS:
                assert paired.sha(SITES) == sites_hash
                qc = publish_case(case, case_rows, arm, sites_hash, method_hash,folds[case], net,device,raw_ct,baseline,original)
                manifests.append({key:qc[key] for key in ('case','arm','actions','changed_voxels','max_abs_delta_hu','output','output_sha256','storage')})
        paired.save_json(HERE / 'summary.json', {'sites_path':str(SITES),'sites_sha256':sites_hash,'baseline_method_sha256':method_hash,
            'untouched_previous_sampler':str(PREVIOUS/'paired.py'),'wrapper_sha256':paired.sha(Path(__file__)),
            'cohort':paired.CASES,'affected_cases':sorted(c for c in sites if sites[c]),'arms':ARMS,
            'actions_fraction_cap_hu':{arm:paired.ACTIONS[ACTION[arm.split('_')[1]]] for arm in ARMS},
            'diffusion_updates_at_last_two_steps':[0.5,1.0], 'export_dtype':'int16 HU', 'records':manifests})


if __name__ == '__main__':
    main()

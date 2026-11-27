"""Recompute official preprocessing on a whole low-dose case; retain only point crops."""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import os

import nibabel as nib
import numpy as np
from nnunetv2.utilities.plans_handling.plans_handler import PlansManager

HERE = Path(__file__).resolve().parent
DATA = HERE.parent.parent
CT = DATA / 'detectors-v1' / 'ct'
MODEL = DATA / 'models' / 'AtlasNet-Tumors' / 'nnUnet_resencM_trained_lesion_3_organs'
CANDIDATES = DATA / 'atlasnet-ld-blind-v1' / 'candidates' / 'primary.csv'
SITES = HERE.parent / 'training_sites' / 'points.csv'
RULES = json.loads((HERE / 'rules.json').read_text())
CROP = np.array(RULES['crop_shape_zyx'])
WORK = HERE / '.patches'


def sha(path):
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def load_points(table, idfield, pid=None):
    out = []
    with table.open() as handle:
        for row in csv.DictReader(handle):
            if pid is not None and row['pid'] != pid:
                continue
            point = {k:row[k] for k in [idfield,'pid','x','y','z']}
            if idfield == 'candidate_id':
                point['lps'] = [float(row[k]) for k in ['lps_x_mm','lps_y_mm','lps_z_mm']]
            out.append(point)
    return out


def patch_from_volume(data, anchor):
    start = anchor - CROP//2
    stop = start + CROP
    lo = np.maximum(start, 0)
    hi = np.minimum(stop, data.shape[1:])
    if (lo >= hi).any():
        raise ValueError('crop has no overlap with volume')
    destination = tuple(slice(a,b) for a,b in zip(lo-start,hi-start))
    source = tuple(slice(a,b) for a,b in zip(lo,hi))
    patch = np.zeros((1,*CROP), dtype=np.float32)
    patch[(0,*destination)] = data[(0,*source)]
    return patch,start,(lo-start).tolist(),(stop-hi).tolist()


def prepare(pid):
    assert sha(HERE/'rules.json') == (HERE/'rules.sha256').read_text().split()[0]
    assert sha(CANDIDATES) == RULES['candidate_geometry_table_sha256']
    assert sha(SITES) == '3b38b841cd964bdd71d084239350687b17d19f6f207a90638804b995edc951ec'
    assert sha(MODEL/'plans.json') == RULES['plans_sha256']
    assert sha(MODEL/'dataset.json') == RULES['dataset_descriptor_sha256']
    pm = PlansManager(json.loads((MODEL/'plans.json').read_text()))
    config = pm.get_configuration('3d_fullres')
    assert list(pm.transpose_forward) == [0,1,2] and list(config.spacing) == [1.,1.,1.]
    imgpath = CT/(pid+'.nii')
    native = nib.load(imgpath)
    prior = json.loads((DATA/'atlasnet-ld-blind-v1'/'inference'/'.stages'/(pid+'.logits')/'metadata.json').read_text())
    source_hash = sha(imgpath)
    assert prior['source_sha256'] == source_hash
    print(datetime.now(timezone.utc),pid,'start official whole-volume preprocessing',flush=True)
    pp = config.preprocessor_class(verbose=False)
    data, _, props = pp.run_case([str(imgpath)],None,pm,config,str(MODEL/'dataset.json'))
    assert list(data.shape) == prior['input_preprocessed_czyx']
    native_affine = props['nibabel_stuff']['original_affine']
    canonical_affine = props['nibabel_stuff']['reoriented_affine']
    assert np.allclose(native.affine,native_affine)
    assert tuple(nib.aff2axcodes(canonical_affine)) == ('R','A','S')
    assert tuple(nib.aff2axcodes(native_affine)) == ('L','P','S')
    # This cohort's slices are parallel to Cartesian Z. Check before using native adjacent slices.
    assert np.allclose(canonical_affine[:3,:3],np.diag(np.diag(canonical_affine[:3,:3])),atol=1e-6)
    nat_dz = float(native_affine[2,2])
    assert abs(nat_dz-2.) < 1e-6
    crop_lo = np.array(props['bbox_used_for_cropping'])[:,0]
    raw_shape = np.array(props['shape_after_cropping_and_before_resampling'])
    out_shape = np.array(data.shape[1:])
    ratio = out_shape/raw_shape
    effective_spacing = np.array(props['spacing'])/ratio
    audit = dict(pid=pid, source_file=str(imgpath), source_sha256=source_hash,
                 native_shape_xyz=list(native.shape), native_axcodes='LPS', canonical_axcodes='RAS',
                 native_affine_ras=native_affine.tolist(), canonical_affine_ras=canonical_affine.tolist(),
                 planned_spacing_zyx_mm=list(config.spacing),effective_spacing_zyx_mm=effective_spacing.tolist(),
                 interval_between_native_slices_mm=nat_dz, preprocessed_shape_czyx=list(data.shape),
                 bbox_canonical_zyx=props['bbox_used_for_cropping'],preprocessed_shape_matches_prior=True,
                 candidate_points=[],training_points=[])
    groups = [(CANDIDATES,'candidate_id','candidate_points'),(SITES,'site_id','training_points')]
    WORK.mkdir(exist_ok=True)
    for table, idfield, group in groups:
        for row in load_points(table,idfield,pid):
            point = np.array([float(row[k]) for k in ['x','y','z']])
            assert np.all(point >= 0) and np.all(point < np.array(native.shape))
            world = nib.affines.apply_affine(native_affine,point)
            canonical = nib.affines.apply_affine(np.linalg.inv(canonical_affine),world)
            assert np.allclose(canonical, [native.shape[0]-1-point[0],native.shape[1]-1-point[1],point[2]],atol=1e-6)
            cropped = canonical[::-1] - crop_lo
            center = (cropped+0.5)*ratio - 0.5
            anchor = np.floor(center+0.5).astype(int)
            patch, origin,pad_lo,pad_hi = patch_from_volume(data,anchor)
            shifted = center-origin
            assert np.isfinite(patch).all()
            assert patch.std() > 0
            restored = ((shifted+origin+0.5)/ratio-0.5 + crop_lo)[::-1]
            recovered_world = nib.affines.apply_affine(canonical_affine,restored)
            err = float(np.linalg.norm(recovered_world-world))
            assert err < 1e-5
            sid = row[idfield]
            filename = pid + '-' + idfield + '-' + sid + '.npy'
            for delta in [-1,0,1]:
                p_neighbor = point+[0,0,delta]
                world_neighbor = nib.affines.apply_affine(native_affine,p_neighbor)
                c_neighbor = nib.affines.apply_affine(np.linalg.inv(canonical_affine),world_neighbor)
                center_neighbor = (c_neighbor[::-1]-crop_lo+0.5)*ratio-0.5
                assert np.allclose((center_neighbor-center)*effective_spacing, [delta*nat_dz,0,0],atol=1e-6)
            np.save(WORK/filename,patch,allow_pickle=False)
            pt = dict(id=sid,native_xyz=point.tolist(),RAS_mm=world.tolist(),model_zyx=center.tolist(),
                      integer_patch_origin_zyx=origin.tolist(),fractional_center_in_patch_zyx=shifted.tolist(),
                      pad_lower_zyx=pad_lo,pad_upper_zyx=pad_hi,roundtrip_mm=err,
                      patch=filename,patch_sha256=sha(WORK/filename),
                      native_neighbors_on_model_grid_verified=True)
            if 'lps' in row:
                mismatch = float(np.linalg.norm(np.multiply(world,[-1,-1,1])-row['lps']))
                assert mismatch < 1e-5
                pt['lps_error_mm']=mismatch
            audit[group].append(pt)
    temp = WORK/(pid+'.tmp')
    temp.write_text(json.dumps(audit,indent=2)+'\n')
    os.replace(temp,WORK/(pid+'.json'))
    print(datetime.now(timezone.utc),pid,'patches ready',flush=True)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('pid')
    prepare(parser.parse_args().pid)

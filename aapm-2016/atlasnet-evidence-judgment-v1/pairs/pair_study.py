"""Prepare the anonymous packet, independently score and freeze it, then decode."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import secrets
import sys
from collections import Counter
from datetime import datetime, timezone

import nibabel as nib
import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1]
FEATURES = HERE.parent / 'features'
sys.path.insert(0, str(FEATURES))
from native_roi import assess, judgement
from measure import measure

SITES = DATA / 'hu-oracle-seven-v1/sites'
ATLAS = DATA / 'atlasnet-ld-blind-v1/inference'
RAW = DATA / 'detectors-v1/ct'
PACKET = HERE / 'anonymous'
KEY = HERE / 'key.json'


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def check_rules():
    for fn in ('protocol.sha256', 'shared-rule.sha256'):
        for row in (HERE / fn).read_text().splitlines():
            digest, path = row.split(None, 1)
            assert sha(HERE / path.strip()) == digest


def read(path):
    return json.loads(path.read_text())


def save(path, obj):
    with path.open('x') as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write('\n')
    path.chmod(0o444)


def table(path, rows):
    with path.open('x', newline='') as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    path.chmod(0o444)


def prepare():
    prior = read(DATA / 'hu-vessel-review-seven-v1/blind/admin/source_hashes.json')
    coordinate_hash = (SITES / '冻结.sha256').read_text().splitlines()[0].split()
    assert coordinate_hash == [sha(SITES / 'sites.json'), 'sites.json']
    sites = read(SITES / 'sites.json')['cases']
    assert sum(map(len, sites.values())) == 7
    PACKET.mkdir()
    key = []
    digests = {}
    for case, rows in sites.items():
        study = ATLAS / case
        ld = RAW / f'{case}.nii'
        organ = DATA / 'feedback-study-v2/whole/organ' / f'{case}.nii.gz'
        artery = DATA / 'detectors-v1/runs/liver_vessels' / f'{case}.nii.gz'
        labels = study / 'segmentation.nii.gz'
        prob = study / 'liver_lesion_probability.nii.gz'
        imgs = [nib.load(p) for p in (ld, organ, artery, labels, prob)]
        ct = imgs[0]
        for image in imgs[1:]:
            assert image.shape == ct.shape
            assert np.allclose(image.affine, ct.affine, atol=0.001, rtol=0)
        spacing = np.array(ct.header.get_zooms(), dtype='float64')
        meta = read(RAW / f'{case}.json')
        assert meta['case'] == case and len(meta['z_mm']) == ct.shape[2]
        rec = read(study / 'complete.json')
        assert rec['case'] == case and Path(rec['source_file']) == ld
        assert rec['native_affine_validated'] and np.allclose(spacing, rec['native_spacing_xyz_mm'])
        assert rec['native_shape_xyz'] == list(ct.shape)
        hashes = {p: sha(p) for p in (ld, organ, artery, labels, prob)}
        assert hashes[ld] == prior['LD_inputs'][case] == rec['source_sha256']
        assert hashes[organ] == prior['organ_inputs'][case]
        assert all(rec['outputs_sha256'][p.name] == hashes[p] for p in (labels, prob))
        digests[case] = {str(p.relative_to(DATA)): h for p, h in hashes.items()}
        # Decompress each mask and probability map just once per patient.
        arrays = [np.asanyarray(i.dataobj) for i in imgs]
        hx, hy = np.ceil(10 / spacing[:2]).astype(int)
        for site in rows:
            z = site['z']
            assert site['planes'] == list(range(-2, 3))
            assert np.allclose(meta['z_mm'][z-2:z+3], (ct.affine @ np.array(
                [[0]*5, [0]*5, list(range(z-2,z+3)), [1]*5]))[2], atol=.001, rtol=0)
            for role, xname, yname in [('lesion', 'x', 'y'), ('control', 'sham_x', 'sham_y')]:
                x, y = int(site[xname]), int(site[yname])
                assert x == site[xname] and y == site[yname]
                box = np.s_[x-hx:x+hx+1, y-hy:y+hy+1, z-2:z+3]
                hu, coarse, vessel_seg, atlas_seg, probability = [a[box] for a in arrays]
                assert hu.shape == (2*hx+1, 2*hy+1, 5)
                assert set(np.unique(coarse)) <= {0,1} and set(np.unique(vessel_seg)) <= {0,1,2}
                code = secrets.token_hex(8)
                out = PACKET / f'{code}.npz'
                with out.open('xb') as f:
                    np.savez_compressed(f, hu=hu, coarse=coarse.astype(bool),
                                        vessel=vessel_seg == 1, atlas_liver=(atlas_seg >= 14) & (atlas_seg <= 31),
                                        prob=probability, spacing=spacing)
                out.chmod(0o444)
                key.append(dict(code=code, case=case, pair=site['id'], role=role, x=x, y=y, z=z,
                                z_mm=meta['z_mm'][z], dicom_instance=meta['instance'][z]))
    assert len(key) == len({r['code'] for r in key}) == 14
    save(KEY, key)
    save(HERE / 'packet_lock.json', dict(sites_sha256=coordinate_hash[0], key_sha256=sha(KEY),
         native_sources_sha256=digests, packet={p.name:sha(p) for p in sorted(PACKET.glob('*.npz'))}))


def score():
    # Has no access to the contents of the assignment key or patient-specific inputs.
    packet = read(HERE / 'packet_lock.json')['packet']
    assert len(packet) == 14
    rows = []
    planes = []
    for name, digest in packet.items():
        path = PACKET / name
        assert sha(path) == digest
        with np.load(path, allow_pickle=False) as d:
            result, detail = measure(d['hu'], d['coarse'], d['prob'], d['spacing'][:2])
            xyz = np.array(d['hu'].shape) // 2
            local = assess(d['hu'], d['atlas_liver'], d['vessel'], xyz, d['spacing'])
            combo = judgement(result['atlas'], local)
        rows.append(dict(site=path.stem, **result, **local, **combo))
        planes.extend(dict(site=path.stem, **r) for r in detail)
    table(HERE / 'blinded_scores.csv', rows)
    table(HERE / 'blinded_planes.csv', planes)
    save(HERE / 'score_lock.json', dict(time_utc=datetime.now(timezone.utc).isoformat(),
         files={p:sha(HERE / p) for p in ('blinded_scores.csv','blinded_planes.csv','packet_lock.json',
                'pair_study.py','protocol.txt','measure.py','../features/native_roi.py')}))


def decode():
    lock = read(HERE / 'score_lock.json')
    assert all(sha(HERE / p) == h for p,h in lock['files'].items())
    assert sha(KEY) == read(HERE / 'packet_lock.json')['key_sha256']
    key = read(KEY)
    with (HERE / 'blinded_scores.csv').open() as f:
        scores = {r['site']:r for r in csv.DictReader(f)}
    assert {r['code'] for r in key} == set(scores)
    pairs = []
    for pair in sorted({r['pair'] for r in key}):
        positions = {r['role']:r for r in key if r['pair'] == pair}
        a, b = [positions[role] for role in ('lesion','control')]
        assert (a['case'],a['z']) == (b['case'],b['z']) and (a['x'],a['y']) != (b['x'],b['y'])
        rec = dict(pair=pair, case=a['case'], z=a['z'], z_mm=a['z_mm'], dicom_instance=a['dicom_instance'])
        for role, pos in positions.items():
            s = scores[pos['code']]
            for k in ('x','y','code'):
                rec[f'{role}_{k}'] = pos[k]
            for k in ('atlas','evidence','ld_evidence','combined_score','dark_support','bright_support',
                      'vessel_span','vessel_core_fraction','valid_slices','decision'):
                rec[f'{role}_{k}'] = s[k] if k == 'decision' else float(s[k])
        pairs.append(rec)
    table(HERE / 'per_pair.csv', pairs)
    res = {}
    for field in ('atlas','evidence','ld_evidence','combined_score'):
        a, b = (np.array([p[f'{role}_{field}'] for p in pairs]) for role in ('lesion','control'))
        cut = b.max()
        res[field] = dict(lesion_higher=int(sum(a>b)), equal=int(sum(a==b)), control_higher=int(sum(b>a)),
                          max_control_score=float(cut), lesions_strictly_above_max_control=int(sum(a>cut)))
        if field in ('atlas','evidence','combined_score'):
            rule = (lambda value: value > .5) if field == 'atlas' else (lambda value: value >= 1.)
            res[field].update(lesion_calls=int(sum(rule(a))), control_calls=int(sum(rule(b))))
    decisions = {role:dict(Counter(r[f'{role}_decision'] for r in pairs)) for role in ('lesion','control')}
    save(HERE / 'summary.json', dict(decoded_utc=datetime.now(timezone.utc).isoformat(),
         score_lock_sha256=sha(HERE / 'score_lock.json'), pairs=len(pairs),
         cases=len({r['case'] for r in pairs}), comparison=res, categories=decisions))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('step', choices=['prepare','score','decode'])
    step = parser.parse_args().step
    check_rules()
    {'prepare':prepare,'score':score,'decode':decode}[step]()

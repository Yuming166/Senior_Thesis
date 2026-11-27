"""Score all frozen low-dose candidates using the original AAPM experiment's matching rule."""
import csv
import hashlib
import importlib.util
import json
import math
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
DATA = STUDY.parent
CANDIDATES = STUDY / 'candidates'
REFERENCE = DATA / 'blind-astra-v1/results/reference.csv'
LEGACY = DATA / 'blind-astra-v1/code/score.py'
sys.dont_write_bytecode = True
sys.path.insert(0, str(LEGACY.parent))
spec = importlib.util.spec_from_file_location('original_scoring', LEGACY)
original = importlib.util.module_from_spec(spec)
spec.loader.exec_module(original)
PAIR = ('L291_1', 'L291_3')
HARD, PEAK = 'hard_component', 'residual_peak'


def digest(path):
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as handle:
        return list(csv.DictReader(handle))


def save_csv(name, rows, columns=None):
    temp = HERE / (name + '.part')
    with temp.open('w', encoding='utf-8-sig', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=columns or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(HERE / name)


def save_json(name, data):
    temp = HERE / (name + '.part')
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    temp.replace(HERE / name)


def check_hash(path, expected):
    if digest(path) != expected:
        raise ValueError(f'SHA-256 mismatch: {path}')


def verify_freeze():
    marker = CANDIDATES / 'frozen.json'
    payload = json.loads(marker.read_bytes())
    files = payload['files']
    protocol = STUDY / 'protocol.json'
    check_hash(protocol, protocol.with_suffix('.sha256').read_text().split()[0])
    cases = sorted(json.loads(protocol.read_bytes())['cases'])
    assert len(cases) == len(set(cases)) == 10
    required = {'primary.csv', 'hard_all.csv', 'rules.json', 'rules.sha256', 'extract.py', 'code.sha256'}
    required.update(f'cases/{pid}/candidates.json' for pid in cases)
    assert required <= set(files)
    for relative, expected in files.items():
        path = (CANDIDATES / relative).resolve()
        assert path.is_relative_to(CANDIDATES)
        check_hash(path, expected)
    sources = {}
    for pid in cases:
        case_path = CANDIDATES / 'cases' / pid / 'candidates.json'
        inputs = json.loads(case_path.read_bytes())['input_sha256']
        assert len(inputs) >= 6
        for raw, sha in inputs.items():
            path = Path(raw).resolve()
            assert path.is_relative_to(DATA)
            if path not in sources:
                check_hash(path, sha)
                sources[path] = sha
            else:
                assert sources[path] == sha
        expected_names = {f'{pid}.nii', f'{pid}.json', 'segmentation.nii.gz',
                          'liver_lesion_probability.nii.gz', 'complete.json', 'dataset.json'}
        assert expected_names <= {Path(p).name for p in inputs}
    return cases, {'manifest': str(marker), 'manifest_sha256': digest(marker),
                   'member_count': len(files), 'unique_verified_input_files': len(sources),
                   'protocol_sha256': digest(protocol), 'rule_source': str(LEGACY),
                   'rule_sha256': digest(LEGACY)}


def read_points(path, cases, metadata):
    rows = read_csv(path)
    result = []
    for row in rows:
        case = row['pid']
        assert case in cases and row['source'] in (HARD, PEAK)
        x, y, z = float(row['x']), float(row['y']), int(row['z'])
        scan, z_positions = metadata[case]
        assert 0 <= x < scan.shape[0] and 0 <= y < scan.shape[1] and 0 <= z < scan.shape[2]
        lps = nib.affines.apply_affine(scan.affine, [x, y, z]) * [-1., -1., 1.]
        assert np.allclose(lps, [float(row[f'lps_{a}_mm']) for a in 'xyz'], rtol=0, atol=0.01)
        assert abs(float(lps[-1]) - z_positions[z]) < 0.015
        result.append(dict(row, candidate=row['candidate_id'], case=case, alias=case,
                           x=x, y=y, z=z, z_mm=float(z_positions[z]), rank=int(row['rank'])))
    assert len(result) == len({r['candidate'] for r in result})
    return result


def same_case(rows, case):
    return [r for r in rows if r['case'] == case]


def thresholds(g):
    radius = float(g['radius'])
    return radius, max(3., min(8., radius * float(g['sx'])))


def errors(c, g):
    dx, dy = float(c['x']) - float(g['x']), float(c['y']) - float(g['y'])
    dz = abs(float(c['z_mm']) - float(g['z_mm']))
    xy_mm = math.hypot(dx * float(g['sx']), dy * float(g['sy']))
    radius, z_limit = thresholds(g)
    xy_scaled, z_scaled = math.hypot(dx, dy) / radius, dz / z_limit
    return dict(xy_error_mm=xy_mm, z_error_mm=dz, distance_3d_mm=math.hypot(xy_mm, dz),
                normalized_cost=math.hypot(xy_scaled, z_scaled),
                xy_within=int(xy_scaled <= 1), z_within=int(z_scaled <= 1),
                eligible=int(xy_scaled <= 1 and z_scaled <= 1))


def min_error(rows, g):
    return min(rows, key=lambda c: (errors(c, g)['distance_3d_mm'], c['rank'])) if rows else None


def point_details(c, g, prefix):
    values = {k: '' for k in ('candidate', 'rank', 'source', 'x', 'y', 'z', 'z_mm',
                               'xy_error_mm', 'z_error_mm', 'distance_3d_mm',
                               'normalized_cost', 'xy_within', 'z_within', 'eligible')}
    if c:
        values.update({k: c[k] for k in ('candidate', 'rank', 'source', 'x', 'y', 'z', 'z_mm')})
        values.update({k: round(v, 5) if isinstance(v, float) else v for k, v in errors(c, g).items()})
    return {prefix + k: v for k, v in values.items()}


def assignments(cands, refs, cases):
    pairs = original.match(cands, refs, None)
    assert len(pairs) == len(set(pairs.values()))
    for case in cases:
        cs, gs = same_case(cands, case), same_case(refs, case)
        count = 0
        if cs and gs:
            feasible = np.asarray([[errors(c, g)['eligible'] for g in gs] for c in cs], dtype=bool)
            matching = maximum_bipartite_matching(csr_matrix(feasible), perm_type='column')
            count = int((matching >= 0).sum())
        local = {c['candidate']: pairs[c['candidate']] for c in cs if c['candidate'] in pairs}
        assert len(local) == count
        assert all(errors(c, g)['eligible'] for c in cs for g in gs if local.get(c['candidate']) == g['lesion'])
        assert set(local.values()) <= {g['lesion'] for g in gs}
    return pairs


def mask_audit(mask, g, z_positions):
    x, y = float(g['x']), float(g['y'])
    radius, z_tol = thresholds(g)
    lo, hi = np.maximum(0, np.ceil([x - radius, y - radius]).astype(int)), np.minimum(mask.shape[:2], np.floor([x + radius, y + radius]).astype(int) + 1)
    xx, yy = np.ogrid[lo[0]:hi[0], lo[1]:hi[1]]
    xy = (xx - x) ** 2 + (yy - y) ** 2 <= radius ** 2
    k = int(np.argmin(abs(z_positions - float(g['z_mm']))))
    assert abs(z_positions[k] - float(g['z_mm'])) < 0.015
    eligible_planes = np.flatnonzero(abs(z_positions - float(g['z_mm'])) <= z_tol)
    roi = mask[lo[0]:hi[0], lo[1]:hi[1], eligible_planes[0]:eligible_planes[-1] + 1]
    assert len(eligible_planes) == roi.shape[-1]
    n = int(np.count_nonzero(roi & xy[..., None]))
    return {'ref_native_z': k, 'hard_mask_at_reference_center': int(mask[round(x), round(y), k]),
            'hard_mask_voxels_in_match_cylinder': n}


def safe_rate(num, den):
    return num / den if den else None


def score():
    cases, provenance = verify_freeze()
    ct = DATA / 'detectors-v1/ct'
    metadata = {pid: (nib.load(ct / f'{pid}.nii'), np.asarray(json.loads((ct / f'{pid}.json').read_bytes())['z_mm'])) for pid in cases}
    primary = read_points(CANDIDATES / 'primary.csv', cases, metadata)
    hard = read_points(CANDIDATES / 'hard_all.csv', cases, metadata)
    assert len(primary) == 50 and all(p['source'] == HARD for p in hard)
    for pid in cases:
        ps, hs = same_case(primary, pid), same_case(hard, pid)
        assert sorted(c['rank'] for c in ps) == [1, 2, 3, 4, 5]
        assert [c['rank'] for c in hs] == list(range(1, len(hs) + 1))
        ph = [c for c in ps if c['source'] == HARD]
        assert [c['candidate'] for c in ph] == [c['candidate'] for c in hs[:5]]
        assert all((p['x'], p['y'], p['z']) == (h['x'], h['y'], h['z']) for p, h in zip(ph, hs))
    verified_time = datetime.now(timezone.utc).isoformat()
    # The reference is first opened only after the ten-case freeze, source hashes, and point geometry verify.
    refs = [dict(g, alias=g['case']) for g in read_csv(REFERENCE)]
    provenance.update(verified_before_reference_utc=verified_time, reference=str(REFERENCE), reference_sha256=digest(REFERENCE))
    assert len(refs) == len({g['lesion'] for g in refs}) == 31 and {g['case'] for g in refs} <= set(cases)
    arms = {'primary_top5': primary, 'hard_all': hard, 'primary_hard_only': [c for c in primary if c['source'] == HARD],
            'primary_peak_only': [c for c in primary if c['source'] == PEAK]}
    pairs = {arm: assignments(cs, refs, cases) for arm, cs in arms.items()}
    inverse = {a: {v: k for k, v in p.items()} for a, p in pairs.items()}
    by_id = {c['candidate']: c for c in hard + primary}
    pt, groups, scored, lesions, pair_grid, arm_totals = [], [], [], [], [], {}
    diagnoses = sorted({g['diagnosis'] for g in refs})
    for arm, cs in arms.items():
        p = pairs[arm]
        tp, fp = len(p), len(cs) - len(p)
        arm_totals[arm] = dict(candidates=len(cs), matched=tp, missed=31 - tp, unmatched=fp,
                               recall=tp / 31, unmatched_per_case=fp / len(cases), precision=safe_rate(tp, len(cs)))
        for pid in cases:
            local_c, local_g = same_case(cs, pid), same_case(refs, pid)
            hit = [g['lesion'] for g in local_g if g['lesion'] in inverse[arm]]
            pt.append(dict(arm=arm, case=pid, references=len(local_g), candidates=len(local_c), matched=len(hit),
                           missed=len(local_g)-len(hit), unmatched=len(local_c)-len(hit),
                           hard_slots=sum(c['source'] == HARD for c in local_c),
                           peak_slots=sum(c['source'] == PEAK for c in local_c),
                           matched_hard=sum(c['source'] == HARD and c['candidate'] in p for c in local_c),
                           matched_peaks=sum(c['source'] == PEAK and c['candidate'] in p for c in local_c),
                           matched_lesions='|'.join(hit), missed_lesions='|'.join(g['lesion'] for g in local_g if g['lesion'] not in hit)))
        for grp in diagnoses:
            gs = [g for g in refs if g['diagnosis'] == grp]
            hits = [g['lesion'] for g in gs if g['lesion'] in inverse[arm]]
            groups.append(dict(arm=arm, diagnosis=grp, reference=len(gs), matched=len(hits), missed=len(gs)-len(hits),
                               recall=len(hits)/len(gs), matched_lesions='|'.join(hits),
                               missed_lesions='|'.join(g['lesion'] for g in gs if g['lesion'] not in hits)))
        if arm not in ('primary_top5','hard_all'):
            continue
        for c in cs:
            matches = [g['lesion'] for g in same_case(refs, c['case']) if errors(c, g)['eligible']]
            scored.append(dict(arm=arm, case=c['case'], candidate=c['candidate'], rank=c['rank'], source=c['source'],
                               score=c['score'], x=c['x'], y=c['y'], z=c['z'], z_mm=c['z_mm'], matched_lesion=p.get(c['candidate'], ''),
                               unmatched=int(c['candidate'] not in p), eligible_lesions='|'.join(matches)))
    for case in cases:
        local_g = same_case(refs, case)
        if not local_g:
            continue
        scan, z_positions = metadata[case]
        seg = nib.load(STUDY / 'inference' / case / 'segmentation.nii.gz')
        assert scan.shape == seg.shape and np.allclose(seg.affine, scan.affine, rtol=0, atol=0.01)
        labels = np.asanyarray(seg.dataobj)
        mask = (labels >= 23) & (labels <= 31)
        del labels
        local_p, local_h = same_case(primary, case), same_case(hard, case)
        for g in local_g:
            lid = g['lesion']
            selected = by_id.get(inverse['primary_top5'].get(lid))
            uncut = by_id.get(inverse['hard_all'].get(lid))
            eligible = [c for c in local_p if errors(c, g)['eligible']]
            hard_eligible = [c for c in local_h if errors(c, g)['eligible']]
            mask_info = mask_audit(mask, g, z_positions)
            if selected:
                why = 'matched'
            elif eligible:
                why = 'eligible Top5 representative assigned to another lesion'
            elif hard_eligible:
                why = 'eligible hard representative outside Top5'
            elif mask_info['hard_mask_voxels_in_match_cylinder']:
                why = 'hard mask reaches tolerance region, no eligible representative'
            else:
                why = 'no hard mask voxel in tolerance region and no eligible Top5 representative'
            radius, zlim = thresholds(g)
            row = dict(case=case, lesion=lid, diagnosis=g['diagnosis'], ref_x=g['x'], ref_y=g['y'], ref_z_mm=g['z_mm'],
                       sx_mm=g['sx'], sy_mm=g['sy'], radius_pixels=radius, xy_radius_mm=round(radius*float(g['sx']),5), z_limit_mm=zlim,
                       **mask_info, primary_matched=int(bool(selected)), hard_all_matched=int(bool(uncut)),
                       eligible_top5='|'.join(c['candidate'] for c in eligible), eligible_hard_all='|'.join(c['candidate'] for c in hard_eligible),
                       primary_outcome=why, **point_details(selected, g, 'matched_'),
                       **point_details(uncut, g, 'hard_all_matched_'), **point_details(min_error(local_p, g), g, 'nearest_top5_'),
                       **point_details(min_error(local_h, g), g, 'nearest_hard_all_'))
            lesions.append(row)
            if lid in PAIR:
                for c in local_p:
                    pair_grid.append(dict(case=case, lesion=lid, ref_x=g['x'], ref_y=g['y'], ref_z_mm=g['z_mm'],
                                          xy_radius_mm=row['xy_radius_mm'], z_limit_mm=zlim,
                                          officially_matched_lesion=pairs['primary_top5'].get(c['candidate'], ''),
                                          matched_this_lesion=int(selected is not None and c['candidate'] == selected['candidate']),
                                          **point_details(c, g, '')))
    assert len(lesions) == 31 and len(pair_grid) == 10
    pair_results = {}
    for arm in arms:
        matches = {lid: inverse[arm].get(lid) for lid in PAIR}
        pair_results[arm] = {**matches, 'both_distinct': int(all(matches.values()) and len(set(matches.values())) == 2)}
    cysts = [r for r in lesions if 'cyst' in r['diagnosis'].lower()]
    assert any(r['lesion'] == 'L067_4' for r in cysts)
    summary = dict(provenance=provenance, cases=cases, reference_count=len(refs), diagnosis_counts=dict(Counter(g['diagnosis'] for g in refs)),
                   endpoint='Maximum-cardinality, minimum normalized XY/Z cost, one candidate per lesion and one lesion per candidate, within case.',
                   unmatched_definition='A candidate with no one-to-one match to the supplied coordinates. This is an operational FP count, without independent pathology adjudication.',
                   arms=arm_totals,
                   primary_composition={s: {'candidates': sum(c['source'] == s for c in primary),
                                            'matched': sum(c['source'] == s and c['candidate'] in pairs['primary_top5'] for c in primary),
                                            'unmatched': sum(c['source'] == s and c['candidate'] not in pairs['primary_top5'] for c in primary)} for s in (HARD, PEAK)},
                   primary_diagnoses=[r for r in groups if r['arm'] == 'primary_top5'],
                   primary_cysts=dict(references=len(cysts), matched=sum(r['primary_matched'] for r in cysts),
                                     hits=[r['lesion'] for r in cysts if r['primary_matched']], misses=[r['lesion'] for r in cysts if not r['primary_matched']]),
                   L291_pair=pair_results, primary_hits=[r['lesion'] for r in lesions if r['primary_matched']],
                   primary_misses=[r['lesion'] for r in lesions if not r['primary_matched']],
                   primary_miss_reasons=dict(Counter(r['primary_outcome'] for r in lesions if not r['primary_matched'])),
                   checked_utc=datetime.now(timezone.utc).isoformat())
    for arm, cs in arms.items():
        pp = [r for r in pt if r['arm'] == arm]
        assert sum(r['references'] for r in pp) == 31 and sum(r['matched'] for r in pp) == len(pairs[arm])
        assert sum(r['unmatched'] for r in pp) == len(cs)-len(pairs[arm])
        assert sum(r['matched'] for r in groups if r['arm'] == arm) == len(pairs[arm])
    for arm, key in [('primary_top5', 'primary_matched'), ('hard_all', 'hard_all_matched')]:
        assert sum(r[key] for r in lesions) == len(pairs[arm])
    save_csv('per_case.csv', pt)
    save_csv('diagnosis.csv', groups)
    save_csv('per_lesion.csv', lesions)
    save_csv('cysts.csv', cysts)
    save_csv('primary_misses.csv', [r for r in lesions if not r['primary_matched']], list(lesions[0]))
    save_csv('scored_candidates.csv', scored)
    save_csv('L291_pair_top5_distances.csv', pair_grid)
    save_json('summary.json', summary)
    print(json.dumps({'arms': arm_totals, 'primary_composition': summary['primary_composition'],
                      'pair': pair_results, 'cysts': summary['primary_cysts'], 'miss_reasons': summary['primary_miss_reasons']}, ensure_ascii=False))


if __name__ == '__main__':
    score()

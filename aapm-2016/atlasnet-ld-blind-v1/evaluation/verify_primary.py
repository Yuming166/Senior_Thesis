"""Independently enumerate every feasible assignment of the five exported points per case."""
import csv
import hashlib
import itertools
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def read_csv(name):
    with (ROOT / name).open(encoding='utf-8-sig', newline='') as handle:
        return list(csv.DictReader(handle))


def edge_cost(candidate, lesion):
    xy = math.hypot(float(candidate['x']) - float(lesion['ref_x']),
                    float(candidate['y']) - float(lesion['ref_y']))
    dz = abs(float(candidate['z_mm']) - float(lesion['ref_z_mm']))
    radius = float(lesion['radius_pixels'])
    zlimit = float(lesion['z_limit_mm'])
    if xy <= radius and dz <= zlimit:
        return math.hypot(xy / radius, dz / zlimit)
    return None


def verify():
    summary = json.loads((ROOT / 'summary.json').read_text())
    predictions = [r for r in read_csv('scored_candidates.csv') if r['arm'] == 'primary_top5']
    lesions = read_csv('per_lesion.csv')
    patients = [r for r in read_csv('per_case.csv') if r['arm'] == 'primary_top5']
    assert len(predictions) == 50 and len(lesions) == 31 and len(patients) == 10
    by_case = {}
    for patient in patients:
        pid = patient['case']
        cs = [r for r in predictions if r['case'] == pid]
        gs = [r for r in lesions if r['case'] == pid]
        assert len(cs) == 5 and len(gs) == int(patient['references'])
        edges = []
        for c in cs:
            allowed = {None: 0.0}
            for g in gs:
                cost = edge_cost(c, g)
                if cost is not None:
                    allowed[g['lesion']] = cost
            edges.append(allowed)
        feasible = []
        for assignment in itertools.product(*edges):
            nonempty = [lid for lid in assignment if lid]
            if len(set(nonempty)) != len(nonempty):
                continue
            cost = sum(choices[lid] for choices, lid in zip(edges, assignment))
            feasible.append((-len(nonempty), cost, assignment))
        best = min(row[:2] for row in feasible)
        delivered = tuple(r['matched_lesion'] or None for r in cs)
        assert any(assignment == delivered and (n, cost) == best for n, cost, assignment in feasible)
        assert -best[0] == int(patient['matched']) == sum(int(g['primary_matched']) for g in gs)
        for c, lid in zip(cs, delivered):
            if lid:
                assert any(g['lesion'] == lid and g['matched_candidate'] == c['candidate'] for g in gs)
        by_case[pid] = {'feasible_assignments_including_empty': len(feasible), 'max_matches': -best[0],
                        'optimal_normalized_cost': best[1], 'exported_assignment_is_optimal': True}
    assert sum(c['max_matches'] for c in by_case.values()) == summary['arms']['primary_top5']['matched']
    files = ['score_atlas.py', 'verify_primary.py', 'summary.json', 'scored_candidates.csv', 'per_case.csv',
             'per_lesion.csv', 'diagnosis.csv', 'primary_misses.csv', 'L291_pair_top5_distances.csv', 'cysts.csv']
    file_hashes = {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in files}
    result = {'independent_method': 'Exhaustive enumeration of feasible integer assignments at fixed K=5, including no assignment; maximize cardinality, then minimize exact normalized cost.',
              'all_cases_passed': True, 'per_case': by_case, 'checked_file_sha256': file_hashes}
    temp = ROOT / 'selfcheck.json.part'
    temp.write_text(json.dumps(result, indent=2) + '\n')
    temp.replace(ROOT / 'selfcheck.json')
    print(f'{len(by_case)} cases verified.')


if __name__ == '__main__':
    verify()

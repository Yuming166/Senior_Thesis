"""Evaluate paired frozen candidates with the original scorer and independent exact enumeration."""
import argparse
import csv
import hashlib
import importlib.util
import itertools
import json
import math
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
DATA = STUDY.parent
OLD = DATA / 'atlasnet-ld-blind-v1'
PRIMARY = OLD / 'candidates/primary.csv'
OLD_SCORER = OLD / 'evaluation/score_atlas.py'
REF = DATA / 'blind-astra-v1/results/reference.csv'
ORIGINAL = DATA / 'blind-astra-v1/code/score.py'
SOURCES = (HERE / 'protocol.txt', HERE / 'evaluate.py', OLD_SCORER, ORIGINAL,
           OLD / 'candidates/frozen.json', PRIMARY, REF)
MODELS = ('baseline', 'head')
BUDGETS = (10, 5, 20, 42)


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def put_csv(name, rows):
    temp = HERE / (name + '.part')
    with temp.open('w', encoding='utf-8-sig', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(HERE / name)


def put_json(name, data):
    temp = HERE / (name + '.part')
    temp.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    temp.replace(HERE / name)


def sha(path):
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def source_hashes():
    return {str(p.relative_to(DATA)): sha(p) for p in SOURCES}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def original_data():
    spec = importlib.util.spec_from_file_location('original_atlas_scoring', OLD_SCORER)
    atlas = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(atlas)
    freeze = json.loads((OLD / 'candidates/frozen.json').read_bytes())
    require(sha(PRIMARY) == freeze['files']['primary.csv'], 'candidate freeze')
    inputs = read_csv(PRIMARY)
    pts = [dict(row, alias=row['pid'], case=row['pid'], candidate=row['candidate_id'],
                z_mm=float(row['slice_z_mm']), baseline_score=float(row['score'])) for row in inputs]
    cases = sorted({p['pid'] for p in pts})
    require(len(cases) == 10 and set(Counter(p['pid'] for p in pts).values()) == {5}, 'cohort')
    require(len(set(p['candidate_id'] for p in pts)) == len(pts) == 50, 'old point IDs')
    refs = [dict(r, alias=r['case']) for r in read_csv(REF)]
    require(len(refs) == len({r['lesion'] for r in refs}) == 31, 'lesion IDs')
    require({r['case'] for r in refs} <= set(cases), 'reference outside cohort')
    return atlas, pts, cases, refs


def indep_cost(c, g):
    xy = math.dist((float(c['x']), float(c['y'])), (float(g['x']), float(g['y'])))
    dz = abs(float(c['z_mm']) - float(g['z_mm']))
    radius = float(g['radius'])
    z_limit = max(3., min(8., radius * float(g['sx'])))
    if xy <= radius and dz <= z_limit:
        return math.hypot(xy / radius, dz / z_limit)
    return None


class ExactAudit:
    """Enumerate all assignments of each possible subset of a patient's five points."""
    def __init__(self, pts, cases, refs):
        self.eligible = {p['candidate_id']: {} for p in pts}
        self.optima = {}
        self.cases = {}
        for pid in cases:
            cs = [c for c in pts if c['pid'] == pid]
            gs = [g for g in refs if g['case'] == pid]
            ids = tuple(c['candidate_id'] for c in cs)
            for c in cs:
                for g in gs:
                    d = indep_cost(c, g)
                    if d is not None:
                        self.eligible[c['candidate_id']][g['lesion']] = d
            for size in range(len(cs) + 1):
                for subset in itertools.combinations(ids, size):
                    options = [tuple(self.eligible[c]) + (None,) for c in subset]
                    best = (0, 0.)
                    for selected in itertools.product(*options):
                        hits = [g for g in selected if g is not None]
                        if len(hits) != len(set(hits)):
                            continue
                        cost = sum(self.eligible[c][g] for c, g in zip(subset, selected) if g is not None)
                        best = min(best, (-len(hits), cost))
                    self.optima[pid, frozenset(subset)] = (-best[0], best[1])
            self.cases[pid] = self.optima[pid, frozenset(ids)][0]
        require(len(self.optima) == 320, 'expected 32 subsets for each of ten patients')

    def check(self, subset, assignments):
        require(set(assignments) <= {c['candidate_id'] for c in subset}, 'pair outside selected set')
        require(len(assignments) == len(set(assignments.values())), 'duplicate reference claimed')
        for pid in self.cases:
            ids = frozenset(c['candidate_id'] for c in subset if c['pid'] == pid)
            matched = {c: assignments[c] for c in ids if c in assignments}
            cost = sum(self.eligible[c][g] for c, g in matched.items())
            n_opt, cost_opt = self.optima[pid, ids]
            require(n_opt == len(matched) and math.isclose(cost, cost_opt, abs_tol=1e-9, rel_tol=1e-12),
                    f'{pid}: original scorer differs from exact optimum')


def decide(atlas, audit, subset, refs, cases, threshold=None):
    pairs = atlas.assignments(subset, refs, cases)
    audit.check(subset, pairs)
    return dict(calls=frozenset(r['candidate_id'] for r in subset), pairs=pairs,
                inv={g: p for p,g in pairs.items()}, threshold=threshold,
                tp=len(pairs), fp=len(subset) - len(pairs))


def curve(atlas, audit, pts, refs, cases, model):
    key = model + '_score'
    scores = sorted({c[key] for c in pts}, reverse=True)
    points = [decide(atlas, audit, [], refs, cases)]
    for score in scores:
        subset = [c for c in pts if c[key] >= score]
        points.append(decide(atlas, audit, subset, refs, cases, score))
    for left, right in zip(points, points[1:]):
        require(left['tp'] <= right['tp'] and left['fp'] <= right['fp'], 'nonmonotone curve')
    return points


def ids(values):
    return '|'.join(sorted(values))


def metrics(point, refs, cases):
    n = len(point['calls'])
    return dict(threshold='' if point['threshold'] is None else point['threshold'], calls=n,
                tp=point['tp'], fp=point['fp'], fn=len(refs)-point['tp'],
                fp_per_scan=point['fp']/len(cases), sensitivity=point['tp']/len(refs),
                precision=point['tp']/n if n else '', hits=ids(point['inv']))


def flag(value):
    v = str(value).strip().lower()
    if v in ('true', '1', '1.0'):
        return True
    if v in ('false', '0', '0.0'):
        return False
    raise ValueError('invalid frozen call: ' + repr(v))


def attach_predictions(pts):
    oof = STUDY / 'heads/oof.csv'
    manifest = STUDY / 'heads/frozen.json'
    receipt = json.loads(manifest.read_bytes())
    require(sha(oof) == receipt['oof_sha256'], 'OOF manifest hash mismatch')
    rows = read_csv(oof)
    by_key = {(r['pid'], r['candidate_id']): r for r in rows}
    require(len(rows) == len(by_key) == len(pts) and
            set(by_key) == {(p['pid'], p['candidate_id']) for p in pts}, 'OOF coordinate set differs')
    for p in pts:
        row = by_key[p['pid'], p['candidate_id']]
        for coord in 'xyz':
            require(math.isclose(float(row[coord]), float(p[coord]), abs_tol=1e-7, rel_tol=0.),
                    f'{p["candidate_id"]}: {coord} changed')
        require(math.isclose(float(row['baseline_score']), p['baseline_score'], abs_tol=1e-12, rel_tol=1e-12),
                f'{p["candidate_id"]}: original probability changed')
        p['head_score'] = float(row['head_score'])
        require(all(math.isfinite(p[m + '_score']) for m in MODELS), 'nonfinite score')
        for m in MODELS:
            p[m + '_cal_call'] = flag(row[m + '_cal_call'])
    return dict(oof_sha256=sha(oof), prediction_manifest_sha256=sha(manifest))


def compare(label, budget, pair, pts, refs, cases, audit, outputs):
    b, h = pair['baseline'], pair['head']
    before, after = set(b['inv']), set(h['inv'])
    delta = dict(gained=ids(after-before), lost=ids(before-after),
                 retained=ids(before & after), neither=ids({g['lesion'] for g in refs} - before - after))
    main = dict(comparison=label, target_fp_per_scan=budget/len(cases),
                baseline=metrics(b, refs, cases), head=metrics(h, refs, cases),
                net_tp=len(after)-len(before), **delta)
    for model, state in pair.items():
        outputs['points'].append(dict(comparison=label, target_fp_per_scan=budget/len(cases),
                                      model=model, **metrics(state, refs, cases)))
    for g in sorted(refs, key=lambda r: (r['case'], r['lesion'])):
        gid = g['lesion']
        base_id, head_id = b['inv'].get(gid, ''), h['inv'].get(gid, '')
        status = ('retained' if base_id else 'gained') if head_id else ('lost' if base_id else 'neither')
        row = dict(comparison=label, target_fp_per_scan=budget/len(cases), pid=g['case'],
                   lesion=gid, diagnosis=g['diagnosis'], baseline_hit=int(bool(base_id)),
                   head_hit=int(bool(head_id)), change=status, baseline_candidate=base_id,
                   head_candidate=head_id, eligible_candidates=ids(p for p, targets in audit.eligible.items() if gid in targets))
        outputs['lesions'].append(row)
        if 'cyst' in g['diagnosis'].lower():
            outputs['cysts'].append(row)
    for diagnosis in sorted({g['diagnosis'] for g in refs}):
        group = {g['lesion'] for g in refs if g['diagnosis'] == diagnosis}
        outputs['diagnoses'].append(dict(comparison=label, target_fp_per_scan=budget/len(cases),
                                        diagnosis=diagnosis, references=len(group), baseline_tp=len(group & before),
                                        head_tp=len(group & after), gained=ids(group & (after-before)),
                                        lost=ids(group & (before-after)), baseline_hits=ids(group & before),
                                        head_hits=ids(group & after)))
    for pid in cases:
        group = {g['lesion'] for g in refs if g['case'] == pid}
        local = {p['candidate_id'] for p in pts if p['pid'] == pid}
        row = dict(comparison=label, target_fp_per_scan=budget/len(cases), pid=pid, references=len(group))
        for model, state in pair.items():
            calls, hits = len(local & state['calls']), group & set(state['inv'])
            row.update({model+'_calls': calls, model+'_tp': len(hits), model+'_fp': calls-len(hits),
                        model+'_fn': len(group)-len(hits), model+'_hits': ids(hits)})
        row.update(gained=ids(group & (after-before)), lost=ids(group & (before-after)))
        outputs['cases'].append(row)
    for p in pts:
        cid = p['candidate_id']
        row = dict(comparison=label, target_fp_per_scan=budget/len(cases), pid=p['pid'], candidate_id=cid,
                   source=p['source'], original_rank=p['rank'], x=p['x'], y=p['y'], z=p['z'],
                   eligible_lesions=ids(audit.eligible[cid]))
        for model, state in pair.items():
            called = cid in state['calls']
            hit = state['pairs'].get(cid, '')
            row.update({model+'_score': p[model+'_score'], model+'_call': int(called),
                        model+'_match': hit, model+'_operational_fp': int(called and not hit)})
        outputs['candidates'].append(row)
    return main


def main(baseline_only):
    current = source_hashes()
    lock = json.loads((HERE / 'evaluator-lock.json').read_bytes())
    require(lock['sha256'] == current, 'evaluation registration mismatch')
    atlas, pts, cases, refs = original_data()
    audit = ExactAudit(pts, cases, refs)
    baseline = curve(atlas, audit, pts, refs, cases, 'baseline')
    baseline_points = {n: metrics(max((p for p in baseline if p['fp'] == n), key=lambda p: p['tp']), refs, cases)
                       for n in BUDGETS}
    all_pts = baseline[-1]
    cyst_ids = sorted(g['lesion'] for g in refs if 'cyst' in g['diagnosis'].lower())
    geometry = dict(references=len(refs), patients=len(cases), candidates=len(pts),
                    enumerated_patient_subsets=len(audit.optima), tp_ceiling=sum(audit.cases.values()),
                    per_patient_tp_ceiling=audit.cases, full_candidate_hits=sorted(all_pts['inv']),
                    with_any_eligible_candidate=sorted({v for edges in audit.eligible.values() for v in edges}),
                    cyst_eligible_points={g: sorted(cid for cid, edges in audit.eligible.items() if g in edges) for g in cyst_ids},
                    original_baseline_at_exact_fp=baseline_points)
    require(geometry['tp_ceiling'] == all_pts['tp'], 'full candidate ceiling')
    if baseline_only:
        put_json('baseline_geometry_audit.json', geometry)
        return
    hashes = attach_predictions(pts)
    curves = dict(baseline=baseline, head=curve(atlas, audit, pts, refs, cases, 'head'))
    point_rows = [dict(model=model, rule='no_calls' if i == 0 else 'score_ge_threshold', **metrics(p, refs, cases))
                  for model, values in curves.items() for i, p in enumerate(values)]
    outputs = {s: [] for s in ('points', 'cases', 'lesions', 'candidates', 'diagnoses', 'cysts')}
    common = set.intersection(*({p['fp'] for p in points} for points in curves.values()))
    comparisons = []
    for budget in BUDGETS:
        attained = max(n for n in common if n <= budget)
        pair = {model: max((p for p in series if p['fp'] == attained), key=lambda p: p['tp'])
                for model, series in curves.items()}
        label = 'pooled_matched_' + str(budget/len(cases))
        comparisons.append(compare(label, budget, pair, pts, refs, cases, audit, outputs))
    cal = {model: decide(atlas, audit, [p for p in pts if p[model+'_cal_call']], refs, cases)
           for model in MODELS}
    comparisons.append(compare('training_calibrated_1.0', 10, cal, pts, refs, cases, audit, outputs))
    require([len(outputs[s]) for s in ('points','cases','lesions','candidates','diagnoses','cysts')]
            == [10, 50, 155, 250, 30, 15], 'table dimensions')
    for row in comparisons:
        label = row['comparison']
        same = lambda kind: [r for r in outputs[kind] if r['comparison'] == label]
        for m in MODELS:
            target = row[m]
            require(sum(c[m+'_tp'] for c in same('cases')) == sum(l[m+'_hit'] for l in same('lesions'))
                    == sum(d[m+'_tp'] for d in same('diagnoses')) == target['tp'], 'TP totals')
            require(sum(c[m+'_fp'] for c in same('cases')) == sum(c[m+'_operational_fp'] for c in same('candidates'))
                    == target['fp'], 'FP totals')
    put_csv('all_score_thresholds.csv', point_rows)
    for k, name in (('points','operating_points'), ('cases','per_case'), ('lesions','per_lesion'),
                    ('candidates','candidate_decisions'), ('diagnoses','per_diagnosis'), ('cysts','cysts')):
        put_csv(name+'.csv', outputs[k])
    put_json('summary.json', dict(evaluator_lock_sha256=sha(HERE/'evaluator-lock.json'), **hashes,
             evaluated_utc=datetime.now(timezone.utc).isoformat(), geometry=geometry, comparisons=comparisons,
             score_thresholds_tested={m: len(points) for m, points in curves.items()},
             fp_definition='Called coordinate with no match to the supplied references under the original one-to-one rule.'))
    print(json.dumps([{k:r[k] for k in ('comparison','gained','lost')} |
                     {m:(r[m]['tp'],r[m]['fp']) for m in MODELS} for r in comparisons]))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--baseline-only', action='store_true')
    main(parser.parse_args().baseline_only)

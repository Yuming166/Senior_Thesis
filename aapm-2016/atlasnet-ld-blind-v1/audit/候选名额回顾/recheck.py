"""Retrospective CPU budget audit. Extract once at K=20 and score nested exact prefixes."""
import csv
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import nibabel as nib
import numpy as np

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent.parent
sys.dont_write_bytecode = True
sys.path[:0] = [str(STUDY / 'candidates'), str(STUDY / 'evaluation')]
import extract
import score_atlas as score


def extract_case(pid):
    ct_path, slice_path, model_path, seg_path, prob_path, _ = extract.input_paths(pid)
    ct, seg, prob = [nib.load(p) for p in (ct_path, seg_path, prob_path)]
    assert all(i.shape == ct.shape and np.allclose(i.affine, ct.affine, atol=5e-4, rtol=0) for i in (seg, prob))
    slices = json.loads(slice_path.read_bytes())
    regions = json.loads(model_path.read_bytes())['labels']
    rows, hard = extract.extract_arrays(pid, np.asanyarray(seg.dataobj).T, np.asanyarray(prob.dataobj).T,
                                        ct.affine, slices, regions, 20)
    frozen = json.loads((extract.HERE / 'cases' / pid / 'candidates.json').read_bytes())
    assert rows[:5] == frozen['primary'] and hard == frozen['hard_all']
    return rows


def save_rows(name, rows):
    with (HERE / name).open('w', newline='', encoding='utf-8-sig') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    cases, provenance = score.verify_freeze()
    summary = json.loads((score.HERE / 'summary.json').read_bytes())
    for field in ('manifest_sha256', 'rule_sha256', 'protocol_sha256'):
        assert provenance[field] == summary['provenance'][field]
    assert score.digest(score.REFERENCE) == summary['provenance']['reference_sha256']
    with ProcessPoolExecutor(3) as pool:
        rows = [row for group in pool.map(extract_case, cases) for row in group]
    assert extract.csv_content([c for c in rows if c['rank'] <= 5]) == (extract.HERE / 'primary.csv').read_bytes()
    points_path = HERE / 'top20.csv'
    points_path.write_bytes(extract.csv_content(rows))
    ct = extract.CT
    metadata = {pid: (nib.load(ct / f'{pid}.nii'), np.asarray(json.loads((ct / f'{pid}.json').read_bytes())['z_mm']))
                for pid in cases}
    points = score.read_points(points_path, cases, metadata)
    refs = [dict(g, alias=g['case']) for g in score.read_csv(score.REFERENCE)]
    assert len(refs) == len({g['lesion'] for g in refs}) == 31
    primary = {c['candidate']: c['matched_lesion'] for c in score.read_csv(score.HERE / 'scored_candidates.csv')
               if c['arm'] == 'primary_top5' and c['matched_lesion']}
    details, totals = [], []
    previous = set()
    for k in (5, 10, 20):
        subset = [p for p in points if p['rank'] <= k]
        assignments = score.assignments(subset, refs, cases)
        if k == 5:
            assert assignments == primary
        by_lesion = {lesion: candidate for candidate, lesion in assignments.items()}
        by_candidate = {c['candidate']: c for c in subset}
        hits = set(by_lesion)
        cysts = {g['lesion'] for g in refs if 'cyst' in g['diagnosis'].lower()}
        totals.append(dict(k=k, candidates=len(subset), tp=len(hits), fp=len(subset)-len(hits), fn=len(refs)-len(hits),
                           recall=len(hits)/len(refs), fp_per_case=(len(subset)-len(hits))/len(cases),
                           cysts_matched='|'.join(sorted(hits & cysts)), cysts_total=len(cysts),
                           pair_both_distinct=int({'L291_1','L291_3'} <= hits),
                           gained_from_previous_k='|'.join(sorted(hits-previous)) if previous else '',
                           lost_from_previous_k='|'.join(sorted(previous-hits))))
        for g in refs:
            c = by_candidate.get(by_lesion.get(g['lesion']))
            details.append(dict(k=k, case=g['case'], lesion=g['lesion'], diagnosis=g['diagnosis'], matched=int(c is not None),
                                **score.point_details(c, g, '')))
        previous = hits
    save_rows('budget_summary.csv', totals)
    save_rows('lesion_matches.csv', details)
    print(json.dumps(totals, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()

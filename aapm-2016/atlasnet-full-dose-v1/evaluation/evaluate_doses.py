"""Score blindly frozen low/routine-dose AtlasNet candidates on identical native geometry."""
import csv
import hashlib
import importlib.util
import json
import os
import sys
import tempfile
from collections import Counter
from pathlib import Path

import nibabel as nib
import numpy as np

sys.dont_write_bytecode = True
OUT = Path(__file__).resolve().parent
STUDY = OUT.parent
BASE = STUDY.parent
LOW = BASE / 'atlasnet-ld-blind-v1/candidates'
FULL = STUDY / 'candidates'
PREVIOUS_SEVEN = BASE / 'hu-oracle-seven-v1/evaluation/七处逐病灶命中.csv'
PREVIOUS_MISSES = BASE / 'detectors-full-v1/results/17处低剂量全漏_常规剂量复测.csv'
COMPARE = BASE / 'atlasnet-lopo-enhance-v1/compare_lesions.py'
SCORER = BASE / 'atlasnet-lopo-head-v1/evaluation/evaluate.py'
STATUS = {'gained':'常规新增', 'lost':'常规丢失', 'retained':'两剂量均检出', 'missed':'两剂量均未检出'}


def load_module(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def csv_rows(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def read_json(path):
    return json.loads(path.read_bytes())


def checksum(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def verify_frozen(directory):
    marker = directory / 'frozen.json'
    freeze = read_json(marker)
    assert freeze['primary_k'] == 5 and freeze['primary_rows'] == 50 and 'primary.csv' in freeze['files']
    for name, digest in freeze['files'].items():
        assert checksum(directory / name) == digest, (directory, name)
    return freeze['cohort']


def evaluate_folds(ev, atlas, audit, pts, refs, cases):
    details = []
    calls = []
    for held in cases:
        train_p = [p for p in pts if p['pid'] != held]
        train_g = [g for g in refs if g['case'] != held]
        train_ids = [pid for pid in cases if pid != held]
        assert len(train_ids) == 9 and len(train_p) == 45
        curve = ev.curve(atlas, audit, train_p, train_g, train_ids, 'atlas')
        best = max((p for p in curve if p['fp'] <= 9),
                   key=lambda p: (p['tp'], p['fp'], float('inf') if p['threshold'] is None else p['threshold']))
        th = best['threshold']
        selected = [p for p in pts if p['pid'] == held and th is not None and p['atlas_score'] >= th]
        calls.extend(selected)
        s = ev.decide(atlas, audit, selected, [g for g in refs if g['case'] == held], [held])
        details.append(dict(held_out=held, threshold=th, train_tp=best['tp'], train_fp=best['fp'],
                            held_tp=s['tp'], held_fp=s['fp'], hits='|'.join(sorted(s['inv']))))
    total = ev.decide(atlas, audit, calls, refs, cases)
    assert sum(r['held_tp'] for r in details) == total['tp']
    assert sum(r['held_fp'] for r in details) == total['fp']
    return total, details


def main():
    cases = verify_frozen(LOW)
    assert verify_frozen(FULL) == cases
    arms = dict(raw=LOW/'primary.csv', routine=FULL/'primary.csv')
    compare, ev = load_module(COMPARE), load_module(SCORER)
    atlas = load_module(ev.OLD_SCORER)
    refs = [dict(g, alias=g['case']) for g in csv_rows(ev.REF)]
    dx = {g['lesion']:g['diagnosis'] for g in refs}
    prior = {r['病灶编号']: r for r in csv_rows(PREVIOUS_MISSES) if int(r['常规剂量命中模型数']) > 0}
    assert len(prior) == 7 and set(prior) == {r['lesion'] for r in csv_rows(PREVIOUS_SEVEN)}
    assert len(refs) == len(dx) == 31 and sum('metastasis' in v for v in dx.values()) == 20
    assert sum('Benign cyst' == v for v in dx.values()) == 3

    with tempfile.TemporaryDirectory(dir=OUT, prefix='.score-') as temp:
        stage = Path(temp)
        summary = compare.compare(arms, stage)
        hits = {label: set(sumrow['hits'].split('|'))-{''} for label, sumrow in summary['by_arm'].items()}
        by_id, allhits, geometrically_eligible, held_hits, detail, ceilings, folded = {},{},{},{},[],{},{}
        for label, path in arms.items():
            folder = BASE / ('detectors-v1/ct' if label == 'raw' else 'detectors-full-v1/ct')
            meta = {pid:(nib.load(folder/(pid+'.nii')), np.array(read_json(folder/(pid+'.json'))['z_mm'])) for pid in cases}
            pts = compare.load_arm(atlas, path, cases, meta)
            by_id[label] = {p['candidate_id']:p for p in pts}
            audit = ev.ExactAudit(pts, cases, refs)
            geometrically_eligible[label] = {gid: [cid for cid,gs in audit.eligible.items() if gid in gs] for gid in dx}
            allpoint = ev.decide(atlas, audit, pts, refs, cases)
            allhits[label] = set(allpoint['inv'])
            ceilings[label] = ev.metrics(allpoint,refs,cases)
            combined, fold_rows = evaluate_folds(ev, atlas, audit, pts, refs, cases)
            detail.extend(dict(arm=label, **r) for r in fold_rows)
            folded[label] = ev.metrics(combined,refs,cases)
            held_hits[label] = set(combined['inv'])

        low_baseline = read_json(BASE/'atlasnet-lopo-enhance-v1/raw/summary.json')
        lo = low_baseline['fold_trained_thresholds']
        for key in ('fp','tp','hits'):
            assert folded['raw'][key] == lo[key], key
            if summary['exact_target_attained']:
                assert summary['by_arm']['raw'][key] == low_baseline['pooled_at_ten_unmatched'][key], key
        rows = []
        pooled = csv_rows(stage/'per_lesion.csv')
        for g in sorted(pooled, key=lambda r:r['lesion']):
            gid = g['lesion']
            out = {'病例':g['patient'],'病灶编号':gid,'标注类型':g['diagnosis'],
                   '此前7处':int(gid in prior),'低剂量命中':int(g['raw_hit']),
                   '常规剂量命中':int(g['routine_hit']),'逐灶变化':STATUS[g['routine_vs_raw']]}
            for label, dosage in [('raw','低剂量'),('routine','常规剂量')]:
                cid=g[label+'_candidate']
                out[dosage+'报警编号']=cid
                out[dosage+'命中分数']=by_id[label][cid]['atlas_score'] if cid else ''
                out[dosage+'全部五候选一对一命中']=int(gid in allhits[label])
                out[dosage+'容差内全部候选编号']='|'.join(geometrically_eligible[label][gid])
                out[dosage+'留一阈值命中']=int(gid in held_hits[label])
            rows.append(out)
        changes = Counter(r['routine_vs_raw'] for r in pooled)
        assert changes['gained']-changes['lost'] == len(hits['routine'])-len(hits['raw'])
        seven = [dict(r, 原研究常规命中模型=prior[r['病灶编号']]['常规剂量命中模型']) for r in rows if r['此前7处']]
        assert len(rows) == 31 and len(seven)==7
        summary['protocol'] = 'Empirical paired pooled FROC. Frozen AtlasNet independently scored each native volume; per dose in-cohort operating point. Score ties enter together. Operational FP means unmatched to the available reference.'
        summary['pair_transitions'] = dict(changes)
        summary['prior_seven'] = {arm:sorted(set(prior)&sel) for arm,sel in hits.items()}
        summary['all_5_per_case'] = ceilings
        summary['nine_other_patient_cutoff'] = dict(arms=folded,
               gained=sorted(held_hits['routine']-held_hits['raw']),lost=sorted(held_hits['raw']-held_hits['routine']))
        summary['evidence_sha256'] = {str(f.relative_to(BASE)):checksum(f) for f in
                                     [LOW/'frozen.json', FULL/'frozen.json', ev.REF, PREVIOUS_SEVEN,PREVIOUS_MISSES,
                                      COMPARE,SCORER,Path(__file__)]}
        compare.write_csv(stage/'31处逐灶对照.csv', rows)
        compare.write_csv(stage/'原有7处逐灶对照.csv', seven)
        compare.write_csv(stage/'留一阈值复核.csv', detail)
        (stage/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
        files = sorted(p for p in stage.iterdir() if p.name!='summary.json') + [stage/'summary.json']
        for f in files:
            os.replace(f, OUT/f.name)
    print(json.dumps(summary,ensure_ascii=False),flush=True)

if __name__ == '__main__':
    main()

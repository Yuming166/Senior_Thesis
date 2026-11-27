"""Verified frozen predictions, empirical score thresholds and independent exact matching."""
import csv
import hashlib
import importlib.util
import json
import math
import sys
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
DATA = HERE.parent.parent
PRIOR = DATA / 'atlasnet-lopo-head-v1'
FUSION = HERE.parent / 'fusion'
INNER = HERE.parent / 'inner'
MODELS = ('baseline','head','fusion')
BUDGETS = (10,5,20,42)
PROTOCOL_SHA = '2f3edc4fc2f385913067b480f4a593ac171e68cd71d4fa06f07df49b182567f5'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify(ok, message):
    if not ok:
        raise ValueError(message)


def j(path):
    return json.loads(path.read_bytes())


def write_csv(name, rows):
    tmp = HERE / (name + '.part')
    with tmp.open('w', encoding='utf-8-sig', newline='') as out:
        writer = csv.DictWriter(out,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(HERE/name)


def keyed(rows, pts):
    index = {(r['pid'],r['candidate_id']): r for r in rows}
    verify(len(rows)==len(index)==len(pts)==50 and
           set(index)=={(p['pid'],p['candidate_id']) for p in pts}, 'outer candidate keys')
    return index


def read_inputs(ev, pts, refs, cases):
    marker = j(FUSION/'frozen.json')
    prior_marker = j(PRIOR/'heads/frozen.json')
    inner_marker = j(INNER/'frozen.json')
    for base,receipt in ((FUSION,marker),(INNER,inner_marker),(PRIOR/'heads',prior_marker)):
        for name,expected in receipt['files'].items():
            verify(sha(base/name)==expected,'manifest '+name)
    verify(sha(FUSION/'oof.csv')==marker['oof_sha256'],'fusion checksum')
    verify(sha(PRIOR/'heads/oof.csv')==marker['previous_oof_sha256']==prior_marker['oof_sha256'],'prior checksum')
    verify(sha(ev.REF)==marker['reference_sha256'] and sha(ev.PRIMARY)==marker['source_geometry_sha256'], 'geometry')
    verify(set(cases)==set(marker['cohort'])==set(prior_marker['cohort']), 'cohort')
    old = keyed(ev.read_csv(PRIOR/'heads/oof.csv'),pts)
    new = keyed(ev.read_csv(FUSION/'oof.csv'),pts)
    cutoffs = {}
    cohort = set(cases)
    def native_ids(pids):
        return {p['candidate_id'] for p in pts if p['pid'] in pids}
    def ref_ids(pids):
        return {g['lesion'] for g in refs if g['case'] in pids}
    prior_folds = j(PRIOR/'heads/folds.json')
    fusion_folds = j(FUSION/'folds.json')
    inner_folds = j(INNER/'folds.json')
    verify({f['held_out_pid'] for f in prior_folds} == {f['outer_pid'] for f in fusion_folds} == cohort and
           len(prior_folds)==len(fusion_folds)==10, 'outer fold keys')
    for f in prior_folds:
        pid = f['held_out_pid']
        other = cohort - {pid}
        verify(set(f['training_pids'])==other and set(f['train_candidate_ids'])==native_ids(other)
               and set(f['train_site_ids'])==ref_ids(other)
               and set(f['scored_held_out_candidate_ids'])==native_ids({pid}), 'prior held-out IDs')
        cal = marker['calibration'][pid]
        cutoffs[pid] = {'head':f['head_calibration']['threshold'],
                        **{m:cal[m+'_calibration']['threshold'] for m in ('baseline','fusion')}}
    for f in fusion_folds:
        other = cohort - {f['outer_pid']}
        verify(set(f['training_pids'])==other==set(f['training_reference_shards_sha256'])
               and f['validation_candidates']==len(native_ids(other))
               and f['validation_references']==len(ref_ids(other)), 'fusion validation IDs')
    verify({tuple(sorted(f['excluded_pids'])) for f in inner_folds}==set(combinations(sorted(cases),2))
           and len(inner_folds)==45, 'inner fold keys')
    for f in inner_folds:
        other = cohort - set(f['excluded_pids'])
        verify(set(f['training_pids'])==other and set(f['train_candidate_ids'])==native_ids(other)
               and set(f['train_site_ids'])==ref_ids(other), 'inner held-out IDs')
    for p in pts:
        pid,cid = p['pid'],p['candidate_id']
        a,b = old[pid,cid],new[pid,cid]
        for k in 'xyz':
            verify(float(p[k])==float(a[k])==float(b[k]), 'coordinate '+cid)
        for m in MODELS:
            k = m+'_score'
            value = float(b[k])
            verify(math.isfinite(value),'score '+cid)
            if m in ('baseline','head'):
                verify(value==float(a[k]),'prior score '+cid)
            if m=='baseline':
                verify(value==p[k],'native score '+cid)
            p[k] = value
            flagkey = m+'_cal_call'
            p[flagkey] = ev.flag(b[flagkey] if flagkey in b else a[flagkey])
            if m in ('baseline','head'):
                verify(p[flagkey]==ev.flag(a[flagkey]),'prior call '+cid)
            p[m+'_cutoff'] = t = cutoffs[pid][m]
            verify(p[flagkey]==(t is not None and value>=t),'frozen call/cutoff '+cid)
        p['w_head'] = w = float(b['w_head'])
        verify(w==marker['weights'][pid] and math.isclose(p['fusion_score'],(1-w)*p['baseline_score']+w*p['head_score'],
               rel_tol=1e-13,abs_tol=1e-13), 'frozen blend '+cid)
    return dict(protocol_sha256=PROTOCOL_SHA, fusion_oof_sha256=sha(FUSION/'oof.csv'),
                fusion_manifest_sha256=sha(FUSION/'frozen.json'), prior_oof_sha256=sha(PRIOR/'heads/oof.csv'),
                reference_sha256=sha(ev.REF), native_candidate_sha256=sha(ev.PRIMARY),
                outer_training_patient_and_reference_id_sets_verified=10, inner_training_id_sets_verified=45,
                unchanged_coordinates_and_previous_scores=50)


def rank_fields(value, scores, prefix):
    return {prefix+'_first':1+sum(s>value for s in scores),prefix+'_last':sum(s>=value for s in scores)}


def ids(values):
    return '|'.join(sorted(values))


def main():
    verify(sha(HERE/'protocol.json')==PROTOCOL_SHA,'protocol checksum')
    for name,expected in j(HERE/'protocol.json')['input_sha256'].items():
        verify(sha(DATA/name)==expected,'registered source '+name)
    spec = importlib.util.spec_from_file_location('previous_evaluation',PRIOR/'evaluation/evaluate.py')
    ev = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ev)
    verify(ev.source_hashes()==j(PRIOR/'evaluation/evaluator-lock.json')['sha256'],'previous registered sources')
    atlas,pts,cases,refs = ev.original_data()
    audit = ev.ExactAudit(pts,cases,refs)
    hashes = read_inputs(ev,pts,refs,cases)
    curves = {m:ev.curve(atlas,audit,pts,refs,cases,m) for m in MODELS}
    common = set.intersection(*({p['fp'] for p in series} for series in curves.values()))
    selections = {}
    for budget in BUDGETS:
        attained = max(n for n in common if n<=budget)
        pair = {m:max((p for p in series if p['fp']==attained),key=lambda p:p['tp']) for m,series in curves.items()}
        selections['pooled_'+str(budget)] = (budget,pair)
    cal = {m:ev.decide(atlas,audit,[p for p in pts if p[m+'_cal_call']],refs,cases) for m in MODELS}
    selections['training_calibrated'] = (10,cal)
    prior_report = j(PRIOR/'evaluation/summary.json')['comparisons']
    thresholds = [dict(model=m,rule='inclusive' if i else 'empty',**ev.metrics(p,refs,cases))
                  for m,series in curves.items() for i,p in enumerate(series)]
    static = {}
    for p in pts:
        for m in MODELS:
            cid,score = p['candidate_id'],p[m+'_score']
            first = next(s for s in curves[m] if cid in s['calls'])
            static[cid,m] = dict(score=score,**rank_fields(score,[q[m+'_score'] for q in pts],'pooled_rank'),
                                 **rank_fields(score,[q[m+'_score'] for q in pts if q['pid']==p['pid']],'patient_rank'),
                                 fp_at_first_inclusion=first['fp'],matched_at_first_inclusion=first['pairs'].get(cid,''))
    comparisons = {}
    point_rows,case_rows,lesion_rows,candidate_rows,target_rows = [],[],[],[],[]
    cysts = sorted(g['lesion'] for g in refs if 'cyst' in g['diagnosis'].lower())
    focus = {'L067_1','L192_4','L291_1','L291_3',*cysts}
    for label,(budget,pair) in selections.items():
        pooled = label.startswith('pooled')
        meta = dict(comparison=label,nominal_fp=budget)
        stats = {m:ev.metrics(p,refs,cases) for m,p in pair.items()}
        changes = {}
        for a,b in combinations(MODELS,2):
            before,after = set(pair[a]['inv']),set(pair[b]['inv'])
            changes[b+'_vs_'+a] = dict(gained=sorted(after-before),lost=sorted(before-after))
        comparisons[label] = dict(nominal_fp=budget,models=stats,changes=changes)
        for m in MODELS:
            point_rows.append(dict(**meta,model=m,**stats[m]))
        for m in ('baseline','head'):
            previous_label = 'pooled_matched_'+str(budget/len(cases)) if pooled else 'training_calibrated_1.0'
            previous = next(r for r in prior_report if r['comparison']==previous_label)[m]
            if stats[m]['fp']==previous['fp'] or not pooled:
                verify(stats[m]==previous,'previous report '+label+' '+m)
        for pid in cases:
            local = {p['candidate_id'] for p in pts if p['pid']==pid}
            group = {g['lesion'] for g in refs if g['case']==pid}
            row = dict(**meta,pid=pid,references=len(group))
            for m,s in pair.items():
                called,hits = local & s['calls'],group & set(s['inv'])
                row.update({m+'_calls':len(called),m+'_tp':len(hits),m+'_fp':len(called)-len(hits),
                            m+'_fn':len(group)-len(hits),m+'_hits':ids(hits)})
            case_rows.append(row)
        for g in refs:
            gid = g['lesion']
            eligible = [p for p in pts if gid in audit.eligible[p['candidate_id']]]
            row = dict(**meta,pid=g['case'],lesion=gid,diagnosis=g['diagnosis'],
                       eligible_candidates=ids(p['candidate_id'] for p in eligible))
            for m,s in pair.items():
                cid = s['inv'].get(gid,'')
                row.update({m+'_hit':int(bool(cid)),m+'_candidate':cid})
                if gid not in focus:
                    continue
                for p in eligible or [None]:
                    candidate = p['candidate_id'] if p else ''
                    called = candidate in s['calls']
                    match = s['pairs'].get(candidate,'')
                    detail = static[candidate,m] if p else {k:'' for k in next(iter(static.values()))}
                    fold = next(q for q in pts if q['pid']==g['case'])
                    target_rows.append(dict(**meta,pid=g['case'],lesion=gid,diagnosis=g['diagnosis'],model=m,
                        candidate_id=candidate,eligible=int(bool(candidate)),**detail,
                        threshold=s['threshold'] if pooled else fold[m+'_cutoff'],w_head=fold['w_head'],
                        candidate_called=int(called),matched_to=match,matched_target=int(match==gid),
                        operational_fp=int(called and not match)))
            lesion_rows.append(row)
        for p in pts:
            cid = p['candidate_id']
            row = dict(**meta,pid=p['pid'],candidate_id=cid,x=p['x'],y=p['y'],z=p['z'],w_head=p['w_head'],
                       eligible_lesions=ids(audit.eligible[cid]))
            for m,s in pair.items():
                called,match = cid in s['calls'],s['pairs'].get(cid,'')
                detail = dict(**static[cid,m],threshold=s['threshold'] if pooled else p[m+'_cutoff'],
                              called=int(called),matched_to=match,operational_fp=int(called and not match))
                row.update({m+'_'+k:v for k,v in detail.items()})
            candidate_rows.append(row)
        for m in MODELS:
            verify(stats[m]['tp']==sum(r[m+'_tp'] for r in case_rows if r['comparison']==label)
                   ==sum(r[m+'_hit'] for r in lesion_rows if r['comparison']==label),'TP totals')
            verify(stats[m]['fp']==sum(r[m+'_fp'] for r in case_rows if r['comparison']==label)
                   ==sum(r[m+'_operational_fp'] for r in candidate_rows if r['comparison']==label),'FP totals')
    verify(len(lesion_rows)==155 and len(case_rows)==50 and len(candidate_rows)==250,'output dimensions')
    for name,rows in [('all_score_thresholds',thresholds),('operating_points',point_rows),('per_case',case_rows),
                      ('per_lesion',lesion_rows),('candidate_decisions',candidate_rows),('target_candidates',target_rows)]:
        write_csv(name+'.csv',rows)
    geometry = dict(patients=len(cases),references=len(refs),candidates=len(pts),
                    patients_without_reference=[pid for pid in cases if not any(g['case']==pid for g in refs)],
                    enumerated_patient_subsets=len(audit.optima),tp_ceiling=sum(audit.cases.values()),
                    full_set_matches=curves['baseline'][-1]['pairs'],
                    cyst_eligible={g:[cid for cid,edges in audit.eligible.items() if g in edges] for g in cysts})
    summary = dict(evaluated_utc=datetime.now(timezone.utc).isoformat(),**hashes,geometry=geometry,comparisons=comparisons)
    temp = HERE/'summary.json.part'
    temp.write_text(json.dumps(summary,ensure_ascii=False,allow_nan=False,indent=2)+'\n')
    temp.replace(HERE/'summary.json')
    for label,r in comparisons.items():
        print(label,{m:(d['tp'],d['fp']) for m,d in r['models'].items()},r['changes'])


if __name__=='__main__':
    main()

"""Audit the three clinical targets from frozen scores with a separate geometric matcher."""
import csv
import hashlib
import json
import math
from collections import Counter
from itertools import product
from pathlib import Path


study = Path(__file__).resolve().parents[1]
data = study.parent
targets = ('L067_1', 'L192_4', 'L291_1')
models = ('baseline', 'head', 'fusion')
model_names = dict(baseline='AtlasNet', head='轻量判别头', fusion='融合')


def read(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def edge(candidate, ref):
    if candidate['pid'] != ref['case']:
        return None
    radius = float(ref['radius'])
    dxy = math.dist(tuple(float(candidate[a]) for a in ('x','y')),
                    tuple(float(ref[a]) for a in ('x','y'))) / radius
    dz = abs(float(candidate['slice_z_mm']) - float(ref['z_mm']))
    dz /= max(3, min(8, radius*float(ref['sx'])))
    if dxy<=1 and dz<=1:
        return math.hypot(dxy,dz)
    return None


class Matcher:
    def __init__(self, candidates, refs):
        self.lookup = {}
        patients = sorted({c['pid'] for c in candidates})
        for pid in patients:
            pts = [c for c in candidates if c['pid']==pid]
            assert len(pts)==5
            for mask in range(32):
                cs = [c for i,c in enumerate(pts) if mask & (1<<i)]
                possible = []
                for c in cs:
                    found = [(g['lesion'],cost) for g in refs if (cost:=edge(c,g)) is not None]
                    possible.append([('',0.), *found])
                best = (1,math.inf)
                pairs = {}
                for choice in product(*possible):
                    selected = {c['candidate_id']:g for c,(g,_) in zip(cs,choice) if g}
                    if len(set(selected.values())) != len(selected):
                        continue
                    key = (-len(selected), sum(cost for _,cost in choice))
                    if key < best:
                        pairs, best = selected, key
                self.lookup[pid, frozenset(c['candidate_id'] for c in cs)] = pairs
        self.patients = patients

    def score(self, calls):
        assigned = {}
        for pid in self.patients:
            selected = frozenset(c['candidate_id'] for c in calls if c['pid']==pid)
            assigned.update(self.lookup[pid, selected])
        return dict(tp=len(assigned), fp=len(calls)-len(assigned),
                    matches={g:c for c,g in assigned.items()})


def main():
    path = study/'fusion/oof.csv'
    assert json.loads((study/'fusion/frozen.json').read_text())['oof_sha256']==sha(path)
    scored = {r['candidate_id']:r for r in read(path)}
    original = read(data/'atlasnet-ld-blind-v1/candidates/primary.csv')
    previous = {r['candidate_id']:r for r in read(data/'atlasnet-lopo-head-v1/heads/oof.csv')}
    refs = read(data/'blind-astra-v1/results/reference.csv')
    assert len(refs)==31 and len(scored)==len(previous)==len(original)==50
    for c in original:
        row = scored[c['candidate_id']]
        prior = previous[c['candidate_id']]
        assert all(float(c[n])==float(row[n]) for n in ('x','y','z')) and c['pid']==row['pid']
        for k in ('baseline_score','head_score'):
            assert abs(float(prior[k])-float(row[k]))<1e-12
        w = float(row['w_head'])
        a,h = float(row['baseline_score']),float(row['head_score'])
        assert abs((1.-w)*a+w*h-float(row['fusion_score']))<1e-12
        c.update(row)
    match = Matcher(original,refs)
    assert match.score(original)['tp']==8
    curves, fixed = {}, {}
    for name in models:
        scores = [float(c[name+'_score']) for c in original]
        curve = [match.score([])]
        for cut in sorted(set(scores),reverse=True):
            calls = [r for r,score in zip(original,scores) if score>=cut]
            curve.append(match.score(calls))
        curves[name] = curve
        if name+'_cal_call' in original[0]:
            fixed[name]=match.score([c for c in original if str(c[name+'_cal_call']).lower() in ('1','true','1.0')])
    common = set.intersection(*(set(r['fp'] for r in rows) for rows in curves.values()))
    actual = max(i for i in common if i<=10)
    primary = {k:max((r for r in rows if r['fp']==actual),key=lambda r:r['tp']) for k,rows in curves.items()}
    questions = {
        '保住L067_1且找回另两处中至少一处': lambda m: targets[0] in m and bool(set(targets[1:]) & set(m)),
        '同时覆盖L067_1与L192_4': lambda m: {targets[0],targets[1]}<=set(m),
        '同时覆盖L067_1与L291_1': lambda m: {targets[0],targets[2]}<=set(m),
        '三处均覆盖': lambda m: set(targets)<=set(m)}
    minimum = {q:{k:min((r['fp'] for r in series if condition(r['matches'])),default=None)
                  for k,series in curves.items()} for q,condition in questions.items()}
    weights = {pid:float(next(r['w_head'] for r in original if r['pid']==pid)) for pid in match.patients}
    for c in original:
        assert abs(weights[c['pid']]-float(c['w_head']))<1e-12
    out=study/'audit/三处病灶核验.json'
    out.write_text(json.dumps(dict(primary=primary,actual_fp=actual,train_selected_thresholds=fixed,
                                   minimum_fp_counts=minimum,weights=weights,predictions_sha256=sha(path)),
                              ensure_ascii=False,indent=2)+'\n')
    with (study/'每例一个误报_31处逐灶对照.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['患者','标注病灶','诊断','原模型命中','判别头命中','融合命中','融合相对原模型','融合匹配候选','本折判别头权重'])
        for g in sorted(refs,key=lambda r:(r['case'],r['lesion'])):
            gid=g['lesion']
            b,h,m=(int(gid in primary[k]['matches']) for k in models)
            change=('均漏','新增','丢失','保住')[b*2+m]
            writer.writerow([g['case'],gid,g['diagnosis'],b,h,m,change,primary['fusion']['matches'].get(gid,''),weights[g['case']]])
    print(json.dumps(dict(tp={k:s['tp'] for k,s in primary.items()},common_fp=actual,minimum_fp=minimum,
                         weights=dict(Counter(weights.values()))),ensure_ascii=False))


if __name__=='__main__':
    main()

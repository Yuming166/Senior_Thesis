from pathlib import Path
import csv
from math import ceil
from collections import Counter
import numpy as np

OUT = Path(__file__).resolve().parent
DATA = OUT.parents[1]

def read(path):
    with path.open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))

def write(path, rows):
    with (OUT / path).open('w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

records = read(DATA / 'feedback-study-v2/topology/all-pair-locations.csv')
events = read(DATA / 'feedback-evidence-v1/policy/成对动作回放.csv')
original = {r['位置'] for r in events if float(r['定向收益']) > float(r['标准收益'])}
patients = sorted({r['case'] for r in records})
arms = ['random', 'feedback','sham']
sites = sorted({r['site'] for r in records})
conds = ['uninserted','two','y_dark','one','y_bright']
record = {(r['site'],r['scenario'],r['strategy']):r for r in records}
assert len(original)==26 and len(sites)==240 and len(patients)==10

def score(site, cond, arm):
    return float(record[site,cond,arm]['score'])

def correct_position(site, cond, arm):
    return bool(int(record[site,cond,arm]['found']))

def percentile(values, fraction):
    return sorted(values)[ceil(len(values)*fraction)-1]

rules = ['共用标准阈值','各动作患者外阈值','事后各动作24个背景报警']
cutoffs = {}
for i, p in enumerate(patients):
    others = set(patients[i%2::2])-{p}
    assert len(others)==4
    for arm in arms:
        for rule in rules:
            source = 'random' if rule==rules[0] else arm
            neg = [score(s,'uninserted',source) for s in sites if (s.split('-')[0] in others or rule==rules[2])]
            cutoffs[rule,p,arm] = percentile(neg,.9)

summary, details = [], []
for rule in rules:
    found = {a:set() for a in arms}
    stats = {a:Counter() for a in arms}
    for s in sites:
        pat=s.split('-')[0]
        for a in arms:
            for c in conds:
                alarm=score(s,c,a)>cutoffs[rule,pat,a]
                stats[a][c+'_alarm'] += int(alarm)
                if alarm and correct_position(s,c,a):
                    stats[a][c+'_both']+=1
                    if c=='two':
                        found[a].add(s)
    pos = found['feedback'] - found['random']
    loss = found['random'] - found['feedback']
    for s in sites:
        pat=s.split('-')[0]
        src=score(s,'two','random')>cutoffs[rule,pat,'random']
        localized=correct_position(s,'two','random')
        if s in pos:
            mode=('位置、分数都未过' if not (src or localized) else '仅分数未过' if localized else '仅位置未过')
        else:
            mode=''
        details.append({'阈值':rule,'患者':pat,'位置':s,'原26之一':int(s in original),'标准双灶正确':int(s in found['random']),
                        '定向双灶正确':int(s in found['feedback']),'错位双灶正确':int(s in found['sham']),
                        '定向新增':int(s in pos),'定向丢失':int(s in loss),'新增时标准图失败在哪':mode})
    summary.append({'阈值':rule,**{a+'正确双灶':len(found[a]) for a in arms},
                    **{a+'空背景报警':stats[a]['uninserted_alarm'] for a in arms},
                    **{a+'暗Y两支误拆':stats[a]['y_dark_both'] for a in arms},
                    '定向较标准新增':len(pos),'定向较标准丢失':len(loss),'新增中原26':len(pos & original),
                    '新增且错位也中':len(pos & found['sham']),'新增且错位未中':len(pos - found['sham'])})
    if rule==rules[0]:
        assert original==pos
    if rule==rules[2]:
        assert all(stats[a]['uninserted_alarm']==24 for a in arms)
write('报警和定位分解.csv',summary)
write('逐位置动作对照.csv',details)
for row in summary:
    print(row)
print(Counter(x['新增时标准图失败在哪'] for x in details if x['阈值']==rules[0] and x['定向新增']))
# Does the score change distinguish injected signal from the same site's background response?
paired=[]
for s in sites:
    z={'病例':s.split('-')[0],'位置':s,'原26之一':int(s in original)}
    shifts={c:score(s,c,'feedback')-score(s,c,'random') for c in conds}
    for c in conds:
        z[c+'_定向较标准得分变化']=round(shifts[c],5)
        z[c+'_扣除同址背景变化']=round(shifts[c]-shifts['uninserted'],5)
    paired.append(z)
write('同址背景扣除.csv',paired)
rng=np.random.default_rng(14)
indices=rng.integers(0,len(patients),size=(10000,len(patients)))
for c in ['two','y_dark']:
    col=c+'_扣除同址背景变化'
    patient_means = np.array([np.mean([r[col] for r in paired if r['病例']==p]) for p in patients])
    print(c, patient_means.mean(), np.quantile(patient_means[indices].mean(1),[.025,.975]))

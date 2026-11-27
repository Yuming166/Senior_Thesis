"""Post-hoc diagnostic of exposure to false alarms on vessel-like hard negatives."""
from collections import defaultdict
import csv
from pathlib import Path

import numpy as np

ROOT=Path(__file__).resolve().parent
with (ROOT/'逐场景重排.csv').open(encoding='utf-8-sig') as f:
    rows=list(csv.DictReader(f))
groups=defaultdict(list)
for row in rows:
    if row['K'] in ('1','5'):
        groups[row['seed'],row['mode'],row['learner'],int(row['K']),row['case']].append(row)
summary=defaultdict(lambda: np.zeros(4,dtype=int))
for (seed,mode,learner,k,patient),grp in groups.items():
    a={world: sorted([float(r['score']) for r in grp if r['scenario']==world],reverse=True)
       for world in ('empty','vessel')}
    cut={w:(x[1]+x[2])/2 for w,x in a.items()}
    assert all(len(x)==24 and x[1]>x[2] for x in a.values())
    for endpoint,c in [('empty_2',cut['empty']),('vessel_2',cut['vessel']),
                       ('both_at_most_2',max(cut.values()))]:
        for row in grp:
            alarm=float(row['score'])>c
            world=row['scenario']
            geo=bool(int(row['localized']))
            vals=(alarm and geo and world=='nodules',alarm and world=='empty',
                  alarm and world=='vessel',alarm and geo and world=='vessel')
            summary[seed,mode,learner,k,endpoint] += np.array(vals)

with (ROOT/'事后双负例误报核对.csv').open('w',encoding='utf-8-sig',newline='') as f:
    writer=csv.writer(f)
    writer.writerow(('seed','mode','learner','K','rule','hits','empty_alarm','vessel_alarm','vessel_split'))
    for key,v in sorted(summary.items()):
        writer.writerow([*key,*v])

for s in ('primary','repeat'):
    for rule in ('empty_2','vessel_2','both_at_most_2'):
        print(s,rule,'frozen_K1',summary[s,'joint','frozen',1,rule], 'rerank_K5',summary[s,'joint','rerank',5,rule])

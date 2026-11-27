"""Trace all frozen candidate decisions to the original numeric evidence and outcomes."""
from collections import Counter
import csv
import json
from pathlib import Path

root=Path(__file__).resolve().parents[1]
out=root/'evaluation'
with (out/'逐病灶归因.csv').open(encoding='utf-8-sig') as f:
    les=list(csv.DictReader(f))
rows=[]
ledger={r['id']:r for r in json.loads((root/'roles/ledger.json').read_text())}
for path in sorted((root/'candidates/cases').glob('L*.json')):
    for c in json.loads(path.read_text())['candidates']:
        cid=c['candidate_id']
        decision=ledger[cid]
        layers=c['layers']
        rec=dict(case=path.stem,candidate=cid,grade=decision['action'],
                 supported='|'.join(str(i) for i in decision['planes']),
                 proposal_match='|'.join(r['lesion'] for r in les if r['proposed']==cid),
                 authorized_match='|'.join(r['lesion'] for r in les if r['authorized']==cid),
                 near_liver_edge=c['context']['near_liver_surface'],
                 reader_HU=decision['quantitative_reason'],reader_anatomy=decision['anatomy_reason'])
        for l in layers:
            rec[f'mean_core_minus_liver_HU_z{l["offset"]:+d}']=l['difference_hu']
        rows.append(rec)
with (out/'180处原始HU轨迹与判读.csv').open('w',encoding='utf-8-sig',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
print(Counter(r['grade'] for r in rows))

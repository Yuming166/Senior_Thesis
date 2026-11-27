"""Post hoc no-retraining replay of two planning policies; not a language-agent experiment."""
from pathlib import Path
import csv,numpy as np
r=Path(__file__).resolve().parent
def read(p):
 with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def main():
 rows=read(r/'candidate_scores.csv')
 cases=sorted({q['case'] for q in rows});site_index=sorted({(q['case'],q['site']) for q in rows});n=len(site_index)
 # A neutral planner precommits to first at same rendering budget; positive prior picks the maximum.
 # Image/policy/seed held fixed here, so this is an algorithmic replay, not language validation.
 scores={(q['case'],q['site'],q['strategy'],int(q['amp'])):q for q in rows if q['k']=='4'}
 outs=[]
 for a in [0,6,12]:
  for st in ['first','best','feedback','sham','random']:
   diffs=[]; sd=[]
   for c,s in site_index:
    f=scores[c,s,'first',a];t=scores[c,s,st,a];sd.append(float(t['review'])-float(f['review']));diffs.append(float(t['judge'])-float(f['judge']))
   outs.append(dict(幅度HU=a,决策策略=st,相对首版选图者响应均差HU=round(np.mean(sd),6),相对首版评分观察者响应标准分均差=round(np.mean(diffs),6)))
 with (r/'策略对候选响应的影响.csv').open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(outs[0]));w.writeheader();w.writerows(outs)
if __name__=='__main__':main()

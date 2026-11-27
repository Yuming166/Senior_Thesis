import numpy as np,csv
from pathlib import Path
root=Path(__file__).resolve().parents[1];out=root/'results'
def rd(n):
 with (out/n).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
patients=rd('每例命中与未匹配.csv')
rows=[];cases=sorted({x['病例'] for x in patients});idx=np.random.default_rng(321).integers(0,len(cases),(5000,len(cases)))
for arm,base in [('feedback','sham'),('feedback','random'),('topo_fb','topo_sham'),('topo_fb','random'),('random','raw'),('first','raw')]:
 for rule in ['全收','留一校准1']:
  for col in ['命中','转移灶命中','未匹配候选']:
   ss={(x['病例'],x['输入']):int(x[col]) for x in patients if x['规则']==rule}
   d=np.array([ss[c,arm]-ss[c,base] for c in cases]);lb,ub=np.quantile(d[idx].mean(1),[.025,.975]); rows.append({'策略':arm,'比较':base,'规则':rule,'端点':col,'总差':int(d.sum()),'每例差':round(d.mean(),3),'每例差聚类2.5分位':round(lb,3),'每例差聚类97.5分位':round(ub,3),'病例改善数':int(sum(d>0))})
with (out/'整例配对差.csv').open('w',newline='',encoding='utf-8-sig') as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

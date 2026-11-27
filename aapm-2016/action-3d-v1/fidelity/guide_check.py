from pathlib import Path
import csv
import numpy as np
from measure import BASE,PREV,OUT,save
def rd(p):
 with p.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def run():
  rows=[]
  storage={}
  for name in ['matched','wrong','center','twin']:
    group=[x for x in rd(BASE/f'render/{name}/physics.csv') if int(x['rank'])==1]
    storage[name]={(r['site'],r['condition']):r for r in group}
    for cond in ['empty','nodules','vessel']:
      ss=[x for x in group if x['condition']==cond]
      b=np.array([float(x['bridge_credibility']) for x in ss])
      change=np.array([float(x['max_change_hu']) for x in ss])
      rows.append({'模式':name,'条件':cond,'位置数':len(b),'桥权重大于0':int((b>0).sum()),'桥权重至少0.25':int((b>=.25).sum()),
                   '桥权重至少0.5':int((b>=.5).sum()),'桥权重均值':round(b.mean(),5),'图块峰值改动中位HU':round(np.median(change),4),
                   '所有图块的峰值改动最大HU':round(np.max(change),4)})
  save('动作强度与连桥证据.csv',rows)
  s=np.load(PREV/'data/scenes.npz')
  d=np.load(BASE/'render/matched/images.npy',mmap_mode='r')[:,:,1]-np.load(BASE/'render/twin/images.npy',mmap_mode='r')[:,:,1]
  assert np.max(np.abs(d[:,0]))==0
  diff=abs(d)
  out=[]
  for j,cond in enumerate(s['conditions']):
    peak=diff[:,j].max((1,2))
    out.append(dict(condition=cond,site_peak_abs_median=float(np.median(peak)),site_peak_abs_p95=float(np.percentile(peak,95)),site_peak_abs_max=float(peak.max()),peaks_over_half_HU=int((peak>.5).sum()),peaks_over_one_HU=int((peak>1).sum())))
  save('同址邻层互换输出差.csv',out)
  print(rows[:3],out)
if __name__=='__main__':run()

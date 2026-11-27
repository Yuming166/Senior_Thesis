from pathlib import Path
import csv, statistics as st
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Circle
import json, numpy as np, nibabel as ni
out=Path(__file__).resolve().parent;base=out.parent
def read(p):
 with (base/p).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def idx(p,k):return {v[k]:v for v in read(p)}
def write(name,rows):
 with (out/name).open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
m=read('detectors-full-v1/results/17处低剂量全漏_常规剂量复测.csv')
h=idx('contrast-audit-v1/results/逐病灶局部对比度.csv','病灶');a=idx('three-slice-study-v1/results/逐病灶三层信号.csv','病灶')
l=idx('contrast-audit-v1/results/关键层标圈与掩膜重叠.csv','病灶');ref=idx('blind-astra-v1/results/reference.csv','lesion');rows=[]
for v in m:
 i=v['病灶编号']; g=ref[i]
 assert all(v[model+'_低剂量']=='0' for model in ['CLIP通用模型','肝病灶专用','肝血管与肿瘤'])
 rows.append({'病例':g['case'],'病灶':i,'组':a[i]['分组'],'类型':v['官方标注类型'],'标圈直径mm':round(2*float(g['radius'])*float(g['sx']),4),
 **{k:h[i][k] for k in h[i] if k.endswith(('绝对差HU','周边波动HU','对比噪声比代理'))},**{k:a[i][k] for k in a[i] if k.endswith(('三层同号','_下2mmHU','_中心HU','_上2mmHU'))},
 '常规剂量命中模型数':v['常规剂量命中模型数'],'常规剂量关键层标圈相交的模型数':sum(int(l[i][k])>0 for k in l[i] if k.startswith('常规剂量')),'共用候选':v['覆盖常规剂量中心但已匹配其他病灶的候选']})
assert len(rows)==len({v['病灶'] for v in rows})==17
write('17处逐病灶特征.csv',rows)
summ=[]
for group in ['仅常规剂量检出','两种剂量均漏']:
 for label in ['全部','仅转移灶']:
  sub=[v for v in rows if v['组']==group and (label=='全部' or v['类型']=='肝转移灶')]
  rec={'组':group,'范围':label,'病灶数':len(sub),'患者数':len(set(v['病例'] for v in sub))}
  for k in ['标圈直径mm','低剂量绝对差HU','常规剂量绝对差HU','低剂量周边波动HU','常规剂量周边波动HU']:
   rec[k+'中位数']=round(st.median([float(v[k]) for v in sub]),4)
  for k in ['低剂量三层同号','常规剂量三层同号']:rec[k+'数']=sum(int(v[k]) for v in sub)
  rec['局部对比噪声比代理逐灶变高数']=sum(float(v['常规剂量对比噪声比代理'])>float(v['低剂量对比噪声比代理']) for v in sub)
  summ.append(rec)
write('按剂量检出分组.csv',summ)
font=FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc')
fig,axs=plt.subplots(2,4,figsize=(11.4,6.4))
for j,i in enumerate(['L291_3','L291_5','L192_3','L291_1']):
 g=ref[i];case=g['case'];r,x,y=map(float,[g['radius'],g['x'],g['y']])
 for k,dir in enumerate(['detectors-v1','detectors-full-v1']):
  d=base/dir/'ct';im=ni.load(d/f'{case}.nii');meta=json.loads((d/f'{case}.json').read_text());z=meta['instance'].index(int(g['instance']))
  rad=round(27/float(g['sx']));s=(slice(round(x)-rad,round(x)+rad+1),slice(round(y)-rad,round(y)+rad+1))
  ax=axs[k,j];ax.imshow(np.asarray(im.dataobj[s+(z,)]).T,cmap='gray',interpolation='nearest',vmin=-20,vmax=160);ax.set_xticks([]);ax.set_yticks([])
  ax.add_patch(Circle((x-round(x)+rad,y-round(y)+rad),r,fill=False,edgecolor='#fab151',lw=.9))
  if k==0:ax.set_title(i+'\n'+('仅常规剂量命中' if j<2 else '两种剂量均未独立命中'),fontproperties=font,fontsize=12)
  if j==0:ax.set_ylabel(('四分之一剂量','常规剂量')[k],fontproperties=font,fontsize=13)
fig.text(.5,.035,'同一代表层、同一窗位/窗宽（70/180 HU）、约 54 mm 视野。橙圈为官方定位标圈，不是肿瘤轮廓。',ha='center',fontproperties=font,fontsize=11)
fig.subplots_adjust(left=.045,right=.992,bottom=.08,top=.91,wspace=.04,hspace=.045)
fig.savefig(out/'四处转移灶两种剂量.png',dpi=145);plt.close(fig)

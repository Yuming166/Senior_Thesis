from pathlib import Path
import csv,hashlib
import numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt,font_manager
p=Path(__file__).resolve().parent
with (p/'位置与形态.csv').open(encoding='utf-8-sig') as fp: meta=list(csv.DictReader(fp))
a=np.load(p/'scenes.npz')
v=a['vols'];d=v[:,1]-v[:,2]
assert len(meta)==len(v)==240 and (d[:,1]==0).all()
assert np.all(np.unique(a['case'],return_counts=True)[1]==24)
sg=v[:,1:].astype('float64')-v[:,:1].astype('float64')
mass=np.sum(sg,axis=(-2,-1))
mismatch=(abs(mass[:,0]-mass[:,1])/abs(mass[:,0])).max()
assert mismatch<1e-5
print('global insertion mass relative discrepancy',mismatch)
rows=[('样本数',len(v)),('两阳性中心层最大像素差HU',abs(d[:,1]).max()),('不同的相邻层数（共480）',np.sum(abs(d[:,[0,2]]).max(axis=(-1,-2))>.1)),('同址两形态邻层最大绝对像素差的中位数HU',np.median(abs(d[:,[0,2]]).max(axis=(-1,-2)))),('同址两形态邻层最大绝对像素差的四分位区间',np.percentile(abs(d[:,[0,2]]).max(axis=(-1,-2)),[25,75]).round(3).tolist()),('最大相对二维HU质量差',float(mismatch))]
for key in ('肝内比例','最近旧图块外缘距离mm','最近本轮其他图块外缘距离mm','中心距mm','基础对比HU','合流距中心层mm'):
 t=[float(x[key]) for x in meta];rows.append((key+' 最小/中位/最大',np.round([min(t),np.median(t),max(t)],3).tolist()))
with (p/'构造审计.txt').open('w') as f:
 for k,u in rows:print(k,u,file=f)
 print('说明：所有位置均从本地10名开发患者的低剂量容积与已有低剂量器官掩膜抽取。每处65×65，原始−2/0/+2 mm三层，标称厚度3mm。候选搜索区13mm内三层均在肝掩膜中。公开已知病灶坐标仅用于离线避开已知病灶，空背景缺少独立病理排除。选择图块时不使用常规剂量、预测得分或模拟图像。新旧及本轮图块按实际65像素正方形和7mm厚物理包围盒留至少0.5mm间隙。采样范围比此前人为右肝区更广。',file=f)
 print('两处模拟结节有不同长宽、倾角、轴外厚度与漂移。分叉在随机一侧于距中心2.45–3.4mm处汇入单一轴，另一侧延续两支。中心层整层所覆盖的3mm均设置为相同截面。每层对12个子层作平均，以近似部分体积。逐子层匹配两种形态的积分衰减，防止总暗度成为类别标签。层间重叠，观测不统计独立。为刻意设计的形态反事实，并非完整血管造影仿真，也不是临床肿瘤。没有在投影域模拟噪声与重建。',file=f)
 print('三种情形顺序为 empty，nodules，vessel，唯一区别为添加的局部信号。xy_truth及临床坐标不得输入推理或规划。所有位置以患者分组，模拟类别、同址不同切片或处理不构成独立患者。',file=f)
font='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
font_manager.fontManager.addfont(font);plt.rcParams['font.family']=font_manager.FontProperties(fname=font).get_name()
i=0
fig,axes=plt.subplots(3,3,figsize=(8,8))
for k in range(3):
 for z in range(3):
  ax=axes[k,z]
  if k==2:im=(v[i,1,z]-v[i,2,z]).T;ax.imshow(im,cmap='RdBu_r',vmin=-15,vmax=15)
  else:ax.imshow(v[i,k+1,z].T,cmap='gray',vmin=-20,vmax=160)
  ax.set_xticks([]);ax.set_yticks([])
  if k==0:ax.set_title(['下邻层 −2 mm','中心层','上邻层 +2 mm'][z])
  if z==0:ax.set_ylabel(['相邻模拟结节','连续暗分叉','同址差值 ±15 HU'][k])
fig.suptitle('同一低剂量肝实质，中心层完全相同，邻层形态不同\n'+str(a['site'][i]))
fig.tight_layout()
fig.savefig(p/'中心匹配与邻层差值.png',dpi=130)
(p/'scenes.sha256').write_text(hashlib.sha256((p/'scenes.npz').read_bytes()).hexdigest()+'  scenes.npz\n')

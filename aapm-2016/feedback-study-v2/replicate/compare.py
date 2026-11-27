from pathlib import Path
import csv, numpy as np
from scipy.stats import rankdata
from matplotlib import pyplot as plt,font_manager
R=Path(__file__).resolve().parent;old=R.parents[1]/'feedback-pilot-v1'
def rows(d,p):
 with (d/p).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def dump(p,v):
 with (R/p).open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=v[0]);w.writeheader();w.writerows(v)
def summarize():
 fams=[('v1',old),('v2',R)]
 primary=[];raw=[]
 for fam,fold in fams:
  v=rows(fold,'逐患者评估.csv');scores=rows(fold,'candidate_scores.csv');sums=rows(fold,'已知信号保留情况.csv');seed=rows(fold,'seed_diversity.csv');review=rows(fold,'重试预算汇总.csv')
  assert len(scores)==15120 and len(seed)==240
  raw.append({(q['case'],q['site'],q['amp']):[float(q[n]) for n in ('judge','at_target','dist_mm','review','truth_score')] for q in scores if q['strategy']=='raw' and q['k']=='4'})
  for strat in ['raw','first','random','best','gated','feedback','sham']:
   out={'生成器':fam,'方案':strat,'每条件图块数':240}
   for amp in [0,6,12]:
    sub=[q for q in v if q['策略']==strat and int(q['插入幅度HU'])==amp and q['预算']=='4']
    assert len(sub)==10
    for name,k in [('固定阈', '图块有响应率_固定' if amp==0 else '响应且距靶4毫米内比例_固定'),('单独校准','图块有响应率_单独校准' if amp==0 else '响应且距靶4毫米内比例_单独校准')]:
     out[f'{name}_{amp}HU_数量']=sum(round(int(q['位置数'])*float(q[k])) for q in sub)
   out['12HU模板传递均值']=next(q['已知信号幅度传递均值_理想值1'] for q in sums if q['次数']=='4' and q['插入幅度HU']=='12' and q['策略']==strat)
   out['12HU判别最大响应AUC患者平均']=next(q['每患者正负图块最大响应AUC均值'] for q in review if q['预算']=='4' and q['插入幅度HU']=='12' and q['策略']==strat)
   out['4普通种子像素SD中位数HU']=round(float(np.median([float(s['seed_sd_HU']) for s in seed])),4)
   primary.append(out)
 assert set(raw[0])==set(raw[1])
 deviations=np.array([np.array(raw[0][k])-raw[1][k] for k in raw[0]])
 assert np.max(np.abs(deviations))<.0002, np.max(np.abs(deviations))
 dump('两代模型直接对照.csv',primary)
 note=['人工插入单靶实验。未打开独立测试病例。','v1、v2共用240个位置，各位置原图评估完全相同（最大绝对差 <0.0002）；分别在其余患者的无插入组校准后报告各自的留出结果，不把阈值按测试病例的病灶标签调节。', 'raw/first/random/best/gated/feedback/sham 分别表示原始低剂量、首版、随机择一、选评分最高版、首版加低剂量约束后择优、向可疑峰反馈、向镜像位置反馈。固定阈值各模型来自其自身首版，此列不可直接跨模型比较；各自阈值的未插入数量可能不完全一致。','两代模型按独立观察者同样规则评估、每患者等权汇总。图块来源重叠，不能视作240位独立患者，也不能代表临床诊断或盲法全肝搜索。','同算力指相同的生成/反馈次数，而非固定浮点运算数；模型结构本身费时不同。']
 for o in primary:note.append(f"{o['生成器']} {o['方案']} 固定阈(空/6/12 HU) {o['固定阈_0HU_数量']}/{o['固定阈_6HU_数量']}/{o['固定阈_12HU_数量']}; 单独校准阈 {o['单独校准_0HU_数量']}/{o['单独校准_6HU_数量']}/{o['单独校准_12HU_数量']}; 12 HU模板传递 {o['12HU模板传递均值']}; 12HU AUROC={o['12HU判别最大响应AUC患者平均']}")
 (R/'两代生成模型_单靶复验说明.txt').write_text('\n'.join(note)+'\n')
 print('\n'.join(note))
if __name__=='__main__':summarize()

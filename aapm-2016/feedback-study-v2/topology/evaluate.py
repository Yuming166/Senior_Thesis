from topology import *
from collections import defaultdict
from scipy.stats import rankdata
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt,font_manager
from matplotlib.backends.backend_pdf import PdfPages
def read(path):
 with path.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def q90(s):
 s=np.sort(s);return s[max(0,math.ceil(.9*len(s))-1)]
def auc(pos,neg):
 return (rankdata(np.r_[pos,neg])[:len(pos)].sum()-len(pos)*(len(pos)+1)/2)/len(pos)/len(neg)
def summary():
 files=sorted((r/'by_case').glob('L???.csv'));assert len(files)==10,len(files)
 data=sum([read(f) for f in files],[]);dump(r/'all-pair-locations.csv',data)
 transfer=sum([read(f.with_stem(f.stem+'_transfer')) for f in files],[])
 plans=sum([read(f.with_stem(f.stem+'_plans')) for f in files],[])
 cases=sorted(set([v['case'] for v in data]))
 assert len(data)==240*5*len(arms)
 rs=[];metrics={}
 for arm in arms:
  for calarm,threshold_type in [('first','固定'),(arm,'本方案校准')]:
   for case in cases:
    sub=[v for v in data if v['case']==case and v['strategy']==arm];assert len(sub)==24*5
    other=[float(v['score']) for v in data if v['case']!=case and v['strategy']==calarm and v['scenario']=='uninserted']
    th=q90(other);assert len(other)==216
    for typ in types:
     for sep in [0,6,9,12]:
      v=[w for w in sub if w['scenario']==typ and (not sep or float(w['separation_mm'])==sep)]
      q=np.array([float(w['score']) for w in v]);hit=q>th;loc=np.array([bool(int(w['found'])) for w in v]);dbl=hit & loc
      rowsig=[x for x in transfer if x['case']==case and x['strategy']==arm and x['scenario']==typ and (not sep or float(x['separation_mm'])==sep)]
      rawdiff=[float(x['gain']) for x in rowsig];rms=[float(x['response_rmse_hu']) for x in rowsig]
      extra={}
      if typ=='two' and not sep:
       for ctrl in ['uninserted','y_dark','y_bright','one']:
        qq=[float(w['score']) for w in sub if w['scenario']==ctrl];extra['AUC_'+ctrl]=round(float(auc(q,qq)),4)
      rs.append(dict(方法=arm,阈值依据=threshold_type,病例=case,条件=typ,中心距mm=sep,背景数=len(v),阈值=round(float(th),4),任意双峰报警数=int(hit.sum()),双峰各命中目标数=int(dbl.sum()),仅按峰位命中数=int(loc.sum()),模板幅度传递比=round(float(np.mean(rawdiff)),4) if rawdiff else '',响应误差HU=round(float(np.mean(rms)),4) if rms else '',**{k:extra.get(k,'') for k in ['AUC_uninserted','AUC_y_dark','AUC_y_bright','AUC_one']}))
      metrics[arm,threshold_type,case,typ,sep]=np.array([hit.mean(),dbl.mean(),loc.mean()])
 dump(r/'逐患者拓扑判别.csv',rs)
 agg=[]
 for arm in arms:
  for th in ['固定','本方案校准']:
   for sep in [0,6,9,12]:
    row=dict(方法=arm,阈值依据=th,双灶中心距mm=sep,每种条件图块数=240 if not sep else 80)
    for typ in types:
     v=[s for s in rs if s['方法']==arm and s['条件']==typ and s['阈值依据']==th and s['中心距mm']==sep]
     assert len(v)==10
     row[typ+'_任何双峰报警']=sum(s['任意双峰报警数'] for s in v);row[typ+'_双峰匹配两坐标']=sum(s['双峰各命中目标数'] for s in v)
     if typ!='uninserted':
      row[typ+'_模板幅度传递比']=round(float(np.mean([s['模板幅度传递比'] for s in v])),4)
     if typ=='two':
      for ctrl in ['uninserted','y_dark','y_bright','one']:row['AUC_two_vs_'+ctrl]=round(float(np.mean([s['AUC_'+ctrl] for s in v])),4) if not sep else ''
    agg.append(row)
 dump(r/'双灶与分叉汇总.csv',agg)
 rng=np.random.default_rng(7711);boot=rng.integers(0,10,(5000,10));diff=[]
 for b in ['random','sham','first','raw','fixed','best']:
  for typ,idx in [('two',1),('y_dark',1),('y_bright',1),('uninserted',0),('one',0),('y_dark',0),('y_bright',0)]:
   for th in ['固定','本方案校准']:
    dv=np.array([metrics['feedback',th,c,typ,0][idx]-metrics[b,th,c,typ,0][idx] for c in cases])*100
    lb,ub=np.quantile(dv[boot].mean(1),[.025,.975])
    diff.append(dict(比较='feedback − '+b,条件=typ,终点='双峰各匹配坐标' if idx else '任意双峰报警',阈值依据=th,百分点差=round(dv.mean(),3),患者自助下限=round(lb,3),患者自助上限=round(ub,3)))
 dump(r/'反馈同预算成对差.csv',diff)
 stats=[]
 for mode in ['feedback','sham']:
  v=[x for x in plans if x['strategy']==mode];off=[float(x['offset_mm']) for x in v]
  stats.append(dict(分组=mode,修改位置数=len(v),平均位移mm=round(np.mean(off),3),位移中位数mm=round(np.median(off),3),位移不足3点5mm比例=round(np.mean(np.array(off)<3.5),4),跨层桥相符比例=round(np.mean([int(x['bridge']) for x in v]),4),采纳率=round(np.mean([int(x['accepted']) for x in v]),4)))
 dump(r/'反馈位置分离检查.csv',stats)
 k=['方法','阈值依据','two_双峰匹配两坐标','y_dark_双峰匹配两坐标','y_dark_任何双峰报警','one_任何双峰报警','uninserted_任何双峰报警']
 for z in agg:
  if z['双灶中心距mm']==0:print([z[i] for i in k],flush=True)
 display(agg)
def display(agg):
 font_manager.fontManager.addfont('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc');plt.rcParams['font.family']='Noto Sans CJK JP';plt.rcParams['axes.unicode_minus']=False
 f,axes=plt.subplots(1,2,figsize=(12,4.9));lab={'raw':'原图','fixed':'固定融合','first':'首次生成','random':'随机一版','best':'最高评分','feedback':'定向反馈','sham':'镜像反馈'}
 for ax,th in zip(axes,['固定','本方案校准']):
  idx=np.arange(len(arms));v=[next(g for g in agg if g['方法']==m and g['阈值依据']==th and g['双灶中心距mm']==0) for m in arms]
  for dx,(col,title,color) in enumerate([('two_双峰匹配两坐标','双灶：两处均正确检出','#126c84'),('y_dark_双峰匹配两坐标','暗分叉：误拆成定位正确的两处','#d19a42'),('uninserted_任何双峰报警','未插入：任意双峰报警','#887da2')]):
   ax.bar(idx+(dx-1)*.25,np.array([row[col] for row in v])*100/240,width=.24,color=color,label=title)
  ax.set_xticks(idx,[lab[k] for k in arms],rotation=25);ax.set_title(th+'阈值');ax.set_ylabel('每 240 个背景中的比例 (%)');ax.grid(axis='y',alpha=.25);ax.set_ylim(bottom=0);ax.spines[['right','top']].set_visible(False)
 axes[0].legend(fontsize=8);f.suptitle('局部双目标搜索：应分开两个病灶，也应避免拆开同一血管');f.tight_layout();f.savefig(r/'双灶与分叉结果.png',dpi=160);plt.close(f)
 # Random-independent site selected by stable non-outcome condition, across raw/paired high-dose reference frames.
 i=4;sx,sy=[bg[k][i] for k in ['sx','sy']]
 sig,pts,gap,amp=synthsignals(str(bg['site'][i]),sx,sy,i)
 fig,axs=plt.subplots(4,5,figsize=(11,8.6))
 for ti,t in enumerate(types):
  for j,ax in enumerate(axs[:,ti]):
   if j==0:
    im=sig[ti,1].T;ax.imshow(im,cmap='coolwarm',vmin=-amp,vmax=amp)
   else:
    im=(bg['q'][i,j-1]+sig[ti,j-1]).T;ax.imshow(im,cmap='gray',vmin=-20,vmax=160)
   ax.set_xticks([]);ax.set_yticks([])
   if ti==0:ax.set_ylabel(['注入信号（HU）','低剂量 −2 mm','低剂量中心层','低剂量 +2 mm'][j])
   if j==0:ax.set_title(['未插入','单灶','两个近邻暗灶','连续暗分叉','连续亮分叉'][ti])
 fig.suptitle(f'模拟信号示例：同一真实肝内背景，同一噪声，中心距 {gap} mm，峰值幅度 {amp} HU');fig.tight_layout();fig.savefig(r/'受控信号示例.png',dpi=140);plt.close(fig)
if __name__=='__main__':summary()

import csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt, numpy as np
from matplotlib import font_manager
R=Path(__file__).resolve().parent
f=font_manager.FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
font_manager.fontManager.addfont(f.get_file());plt.rcParams['font.family']=f.get_name();plt.rcParams['axes.unicode_minus']=False
def rd(n):
 with (R/n).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
a={v['方案']:v for v in rd('两代模型直接对照.csv') if v['生成器']=='v2'};b={v['策略']:v for v in rd('完全相同实验内报警数_对照.csv') if v['模型']=='v2'}
fig,axes=plt.subplots(1,2,figsize=(9.5,4.4),sharey=True);colors=['#546579','#a34f29','#713c93'];arms=['random','feedback','sham'];labels=['同预算随机选择','可疑位置反馈','镜像位置假反馈'];q=np.arange(3);width=.225
for ax,md,title in zip(axes,[a,b],['固定首版阈值','实验内调至相同报警数']):
 for j,(k,c) in enumerate(zip(arms,colors)):
  names=['固定阈_0HU_数量','固定阈_6HU_数量','固定阈_12HU_数量'] if md is a else ['未插入报警数','6HU正确定位数','12HU正确定位数']
  vals=[int(md[k][n]) for n in names];bars=ax.bar(q+(j-1)*width,vals,width*.93,color=c,label=labels[j]);ax.bar_label(bars,fontsize=9,padding=1)
 ax.set_xticks(q,['未插入：报警','−6 HU：定位','−12 HU：定位']);ax.set_title(title);ax.set_ylim(0,47);ax.grid(axis='y',alpha=.18)
axes[0].set_ylabel('图块数（每种条件 240 组）'); fig.suptitle('增大生成模型后，正确与错误位置的反馈仍须在同报警水平下比较')
handles,lg=axes[0].get_legend_handles_labels();fig.legend(handles,lg,loc='lower center',ncol=3,frameon=False,bbox_to_anchor=(.5,0));fig.tight_layout(rect=[0,.12,1,.93]);fig.savefig(R/'单靶反馈_固定与相同报警比较.png',dpi=175)

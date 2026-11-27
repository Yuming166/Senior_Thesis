from pathlib import Path
import csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
p=Path(__file__).resolve().parent
font='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
font_manager.fontManager.addfont(font)
plt.rcParams.update({'font.family':font_manager.FontProperties(fname=font).get_name(),'axes.spines.top':False,'axes.spines.right':False,'font.size':10})
def read(path):
    with path.open(encoding='utf-8-sig') as f: return list(csv.DictReader(f))
cov={(r['seed'],int(r['K'])):r for r in read(p/'候选覆盖及空背景对照.csv') if r['mode']=='joint' and r['case']=='ALL'}
per={(r['seed'],r['learner'],int(r['K'])):r for r in read(p/'不同候选数与误报水平.csv') if r['mode']=='joint' and r['rule']=='case_2'}
ks=[1,3,5,10]
fig,(left,right)=plt.subplots(1,2,figsize=(10.5,4.7))
series=[('double','候选中有正确配对','#007f80'),('localized','重排后选对','#ad6100'),('hits','选对并报警','#583d98')]
for metric,label,color in series:
    for seed,marker,style in [('primary','o','-'),('repeat','x','--')]:
        values=[int((cov[seed,k] if metric=='double' else per[seed,'rerank',k])[metric]) for k in ks]
        left.plot(ks,values,marker=marker,linestyle=style,color=color,linewidth=1.75,label=label if seed=='primary' else None)
left.set_title('同一个重排器，扩大候选范围')
left.set(ylabel='双灶数（共 240 对）',xlabel='每个图块进入重排的候选对数',xticks=ks,ylim=(0,165))
left.legend(frameon=False,loc='upper left')
stages=[('frozen',1),('frozen',5),('rerank',5)]
for metric,label,color in [('hits','双灶正确报警','#583d98'),('vessel_alarm','分叉场景任意双灶报警','#c45a46'),('empty_alarm','空背景报警','#72767d')]:
    for seed,marker,style in [('primary','o','-'),('repeat','x','--')]:
        values=[int(per[seed,kind,k][metric]) for kind,k in stages]
        right.plot([0,1,2],values,marker=marker,linestyle=style,color=color,linewidth=1.75,label=label if seed=='primary' else None)
right.set_title('固定空背景误报，比较训练方法')
right.set(ylabel='报警数（每种场景各 240 个）',ylim=(0,85),xticks=[0,1,2],xticklabels=['仅首对\n旧评分器','前五对\n旧评分器','前五对\n重新训练'])
right.legend(frameon=False,loc='upper left')
for ax in [left,right]:
    ax.grid(axis='y',alpha=.20)
fig.suptitle('五层联合生成图上的候选覆盖、盲检和误报',fontsize=15,y=.99)
fig.subplots_adjust(left=.07,right=.99,bottom=.20,top=.81,wspace=.28)
fig.text(.5,.03,'实线圆点为首轮，虚线叉号为同一批患者更换生成种子的复验。报警工作点为每患者 2/24 个空背景。',ha='center',fontsize=9)
fig.savefig(p/'候选与报警对照.png',dpi=150)

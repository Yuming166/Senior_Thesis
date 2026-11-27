import csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
root=Path(__file__).resolve().parent
def get(path):
    with (root/path).open(encoding='utf-8-sig') as f:
        return {r['arm']:r for r in csv.DictReader(f)}
a=get('特征组对照.csv');b=get('定位监督汇总.csv')
font=font_manager.FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
font_manager.fontManager.addfont(font.get_file());plt.rcParams.update({'font.family':font.get_name(),'axes.unicode_minus':False,'font.size':11})
names=['仅中心','中心＋真实邻层','中心＋错配邻层'];arms=['center','matched','wrong']
fig,axes=plt.subplots(1,3,figsize=(12,3.7),gridspec_kw={'width_ratios':[1.16,1,1]})
for ax in axes: ax.spines[['top','right']].set_visible(False)
v=[float(a[x]['auc']) for x in arms];ys=np.arange(3)
axes[0].barh(ys,v,color=['#788891','#238078','#b07d52']);axes[0].set_yticks(ys,names);axes[0].invert_yaxis();axes[0].set_xlim(.5,.69);axes[0].set_xticks([.5,.55,.6,.65]);axes[0].set_title('区分双灶与暗色分叉');axes[0].set_xlabel('患者等权 AUROC')
for y,num in enumerate(v): axes[0].text(num+.002,y,f'{num:.3f}',va='center')
for j,(table,title) in enumerate([(a,'以场景类别监督'),(b,'以候选定位监督（事后）')],1):
    ax=axes[j];y=np.arange(3)
    for shift,key,color,label in [(-.17,'two_exact24_localized','#238078','定位两个真灶'),(.17,'y_dark_exact24_localized','#c4814d','误拆暗色分叉')]:
        nums=[int(table[x][key]) for x in arms];ax.barh(y+shift,nums,height=.30,color=color,label=label)
        for yi,num in enumerate(nums):ax.text(num+.35,yi+shift,str(num),va='center',fontsize=9)
    ax.set_yticks(y,names if j==1 else ['']*3);ax.invert_yaxis();ax.set_xlim(0,22);ax.set_title(title);ax.set_xlabel('每240个图块中的组数')
handles,labels=axes[-1].get_legend_handles_labels();fig.legend(handles,labels,loc='lower center',bbox_to_anchor=(.70,.09),ncol=2,frameon=False)
fig.text(.70,.042,'两种门控均事后固定为每240个无插入背景报警24次。',ha='center',fontsize=9)
fig.suptitle('补充邻层能提高场景判别，但放行效果取决于监督目标',fontsize=14)
fig.tight_layout(rect=[0,.20,1,.93]);fig.savefig(root/'特征判别与门控.png',dpi=140);plt.close(fig)

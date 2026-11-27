"""Compare the eight stable local simulated results using untuned display and new-seed stored operating points."""
from seed_replay import OUT, ROOT, run_site, NEW_SUFFIX, t, strong
import torch
import csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties, fontManager
from matplotlib.lines import Line2D

def load(path):
    with path.open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))

def main():
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(.09)
    font='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
    fontManager.addfont(font)
    plt.rcParams['font.family']=FontProperties(fname=font).get_name()
    plt.rcParams['axes.unicode_minus']=False
    matching = [r for r in load(OUT/'逐位置配对.csv') if r['设定']=='各动作单独标阈' and r['标阈']=='新种子其余病例标阈' and r['条件']=='two']
    measured={(r['site'],r['strategy']):r for r in load(OUT/'第二种子原始评分.csv') if r['scenario']=='two'}
    details=[]
    device='cuda:0'
    for kind,title in [('新增命中','稳定新增'),('丢失命中','稳定丢失')]:
        chosen=[r for r in matching if r['原'+kind]=='1' and r['新'+kind]=='1']
        assert len(chosen)==4
        fig,axs=plt.subplots(4,3,figsize=(9,11))
        fig.subplots_adjust(left=.03,right=.99,bottom=.10,top=.91,wspace=.03,hspace=.06)
        fig.suptitle(f'相邻双灶模拟  |  定向生成后{title}的四组',fontsize=18,y=.984)
        for k,r in enumerate(chosen):
            case,site=r['病例'],r['位置']
            idx=np.flatnonzero(t.bg['site']==site).item()
            sx,sy=float(t.bg['sx'][idx]),float(t.bg['sy'][idx])
            nsite=int(np.sum(t.bg['case'][:idx]==case))
            model=strong.load_for(case,device)
            truth,raw,random,directed=run_site(model,device,site,sx,sy,nsite,t.bg['q'][idx],NEW_SUFFIX,return_views=True)
            roi=np.hypot(t.ix*sx,t.iy*sy)<=12
            j=t.types.index('two')
            for col, (version, arm, label) in enumerate([(raw,'raw','原始中心层'),(random,'random','标准生成'),(directed,'feedback','定向生成')]):
                scores,a,b=t.judge(version,sx,sy,roi)
                score=round(float(scores[j]),5)
                pred=np.stack((a[j],b[j]))
                dis=np.linalg.norm((pred[:,None]-truth[None])*[sx,sy],axis=2)
                err=float(min(max(dis[0,0],dis[1,1]),max(dis[0,1],dis[1,0])))
                ax=axs[k,col]
                # x/y are the first/second array axes. Transpose to plot in native pixel coordinates.
                ax.imshow(version[j].T,cmap='gray',origin='lower',vmin=-20,vmax=160,extent=[-32.5*sx,32.5*sx,-32.5*sy,32.5*sy],interpolation='nearest')
                tx,ty=((truth-32)*[sx,sy]).T
                px,py=((pred-32)*[sx,sy]).T
                ax.scatter(tx,ty,s=65,marker='o',facecolors='none',edgecolors='#ffcf61',linewidths=1.5)
                ax.scatter(px,py,s=65,marker='+',c='#51f5ee',linewidths=1.8)
                ax.set_xlim(-15,15);ax.set_ylim(-15,15)
                ax.set_xticks([]);ax.set_yticks([])
                th=None; alarm=''; hit=''
                if arm=='raw':
                    ax.text(.035,.95,site,transform=ax.transAxes,color='white',va='top',fontsize=11,bbox=dict(facecolor='black',alpha=.7,linewidth=0,pad=2))
                    info=f'候选误差 {err:.1f} mm'
                else:
                    check=measured[site,arm]
                    assert abs(float(check['score'])-score)<.000011 and abs(float(check['error_mm'])-err)<.000011
                    stem='标准' if arm=='random' else '定向'
                    th=float(r['新'+stem+'阈值'])
                    alarm=score>th;hit=alarm and err<=3.5
                    assert hit==bool(int(r['新'+stem+'定位两靶']))
                    status='命中' if hit else '报警 / 错位' if alarm else '未报警'
                    ax.text(.035,.95,status,transform=ax.transAxes,color='#81e4ae' if hit else '#ffbc9d',va='top',fontsize=10,bbox=dict(facecolor='black',alpha=.8,linewidth=0,pad=2))
                    info=f'得分 {score:.1f}/{th:.1f}    误差 {err:.1f} mm'
                ax.text(.035,.025,info,transform=ax.transAxes,color='white',fontsize=8,bbox=dict(facecolor='black',alpha=.68,linewidth=0,pad=1.5))
                if k==0:ax.set_title(label,fontsize=13)
                details.append(dict(分组=title,患者=case,模拟位置=site,模式=label,得分=score,阈值=th,报警=alarm,两处命中=hit,误差mm=round(err,5),真1像素=','.join(f'{n:.3f}' for n in truth[0]),真2像素=','.join(f'{n:.3f}' for n in truth[1]),候选1像素=','.join(map(str,pred[0])),候选2像素=','.join(map(str,pred[1]))))
        legend=[Line2D([],[],marker='o',markerfacecolor='none',markeredgecolor='#bf8200',linestyle='none',label='插入中心（事后叠加）',markersize=8),Line2D([],[],marker='+',color='#008584',linestyle='none',label='盲搜候选（含未过阈值）',markersize=10)]
        fig.legend(handles=legend,loc='lower center',bbox_to_anchor=(.5,.046),ncol=2,frameon=False,fontsize=11)
        fig.text(.5,.025,'同一 30 × 30 mm 视野，窗位 70 HU、窗宽 180 HU。得分/阈值；误差为最优配对后两处的较大偏差。',ha='center',fontsize=9)
        fig.savefig(OUT/f'{title}四组对照.png',dpi=165,bbox_inches='tight'); plt.close(fig)
    t.dump(OUT/'八组配图盲定位明细.csv',details)
if __name__=='__main__':main()

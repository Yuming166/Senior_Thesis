import numpy as np
from matplotlib import pyplot as plt,font_manager
import matplotlib
from pathlib import Path
from structure import setup, BASE, OUT
matplotlib.use('Agg')
def run():
    raw,_,cases,sites,ph,refs,grids=setup()
    elig=[i for i,g in enumerate(grids) if g[-1][.5]==['separate','connected']]
    i=sorted(elig,key=lambda i:str(sites[i]))[0]
    _,_,_,scale,_=grids[i]
    independent=np.load(BASE/'render/primary/uncoupled.npy',mmap_mode='r')[i]
    joint=np.load(BASE/'render/primary/joint.npy',mmap_mode='r')[i]
    sources=[-ph[i],independent[0:1]-independent,joint[0:1]-joint]
    with np.load(BASE/'data/input.npz') as f:sx,sy=f['sx'][i],f['sy'][i]
    font='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
    font_manager.fontManager.addfont(font);plt.rcParams['font.family']=font_manager.FontProperties(fname=font).get_name()
    fig,axes=plt.subplots(3,6,figsize=(12.5,6.75))
    for c in range(6):
        world=1+c//3;j=c%3
        for layer in range(3):
            ax=axes[layer,c]
            arr=sources[j][world,layer].T
            paint=ax.imshow(arr,origin='lower',cmap='magma',vmin=0,vmax=scale*1.35,interpolation='nearest')
            if arr.min()<.5*scale<arr.max():ax.contour(arr,levels=[.5*scale],colors=['#67d9d6'],linewidths=.65)
            if c==0:ax.set_ylabel(['−2 mm','0 mm','+2 mm'][layer],fontsize=11)
            if layer==0:ax.set_title(['真模板','逐层生成','联合生成'][j],fontsize=11)
            ax.set_xlim(32-10/sx,32+10/sx);ax.set_ylim(32-10/sy,32+10/sy);ax.set_xticks([]);ax.set_yticks([])
    fig.subplots_adjust(left=.065,right=.985,top=.82,bottom=.17,wspace=.05,hspace=.06)
    fig.suptitle('三层上恢复的模拟衰减信号',fontsize=16,y=.98)
    fig.text(.29,.898,'两个结节',ha='center',fontsize=13);fig.text(.75,.898,'连续分叉',ha='center',fontsize=13)
    fig.colorbar(paint,cax=fig.add_axes([.74,.10,.22,.018]),orientation='horizontal').set_label('衰减幅度（HU）',fontsize=8)
    fig.text(.055,.065,f'{sites[i]}，按编号取主阈值下模板可辨的首例。亮度来自同位置空背景输出减去有插入输出。\n青线为统一参考阈值；图展示模拟信号的传递，不是临床上单次扫描可获得的差分图。',fontsize=9)
    fig.savefig(BASE/'三层连通性对照.png',dpi=150);plt.close(fig)
if __name__=='__main__':run()

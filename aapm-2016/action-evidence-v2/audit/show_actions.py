from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt, font_manager
from check_geometry import BASE,acceptable
def main():
    with np.load(BASE/'data/scenes.npz') as f:
        site=f['site'];raw=f['vols'][:,1,1];truth=f['xy_truth'];spacing=np.c_[f['sx'],f['sy']]
    with (BASE/'policy/decisions.csv').open(encoding='utf-8-sig') as f:
        rows={(r['site'],r['policy']):r for r in csv.DictReader(f) if r['condition']=='nodules'}
    r=np.load(BASE/'render/outcomes.npz')
    xy=r['xy'][:,1];scores=r['score'][:,1]
    diff=(xy[:,:,:,None,:] - truth[:,None,None,:,:]) * spacing[:,None,None,None,:]
    d=np.linalg.norm(diff,axis=-1)
    err=np.minimum(np.maximum(d[:,:,0,0],d[:,:,1,1]),np.maximum(d[:,:,0,1],d[:,:,1,0]))
    geo=(err<=3.5)&(scores>-99)
    im=np.load(BASE/'render/images.npy',mmap_mode='r')
    so=sorted(range(len(site)),key=lambda i:str(site[i]))
    a=next(i for i in so if geo[i,0] and not int(rows[str(site[i]),'matched_model_wrong']['geo']) and int(rows[str(site[i]),'matched']['geo']))
    b=next(i for i in so if not geo[i,0] and geo[i,1:].any() and not int(rows[str(site[i]),'matched']['geo']))
    font='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
    font_manager.fontManager.addfont(font);plt.rcParams['font.family']=font_manager.FontProperties(fname=font).get_name()
    fig,axes=plt.subplots(2,4,figsize=(10,5.9))
    for ia,i in enumerate([a,b]):
        s=str(site[i]);m=int(rows[s,'matched']['action'])
        last=int(rows[s,'matched_model_wrong']['action']) if ia==0 else int(np.flatnonzero(geo[i])[0])
        for j,ac in enumerate([None,0,m,last]):
            title=['原始中心层','标准生成','正确邻层选版','同策略错配邻层' if ia==0 else '事后可纠正的动作'][j]
            ax=axes[ia,j]
            ax.imshow((raw[i] if ac is None else im[i,1,ac]).T,cmap='gray',vmin=-20,vmax=160,interpolation='nearest')
            for point in truth[i]:ax.scatter(*point,marker='o',s=100,edgecolors='#ffc157',facecolors='none',lw=1.1)
            if ac is not None:
                for point in xy[i,ac]:ax.scatter(*point,marker='+',s=75,c='#51e3ff',linewidths=1)
                ax.text(.97,.025,f'{err[i,ac]:.1f} mm',ha='right',color='white',fontsize=9,transform=ax.transAxes,bbox=dict(fc='black',alpha=.7,pad=1))
            ax.set_xlim(32-15/spacing[i,0],32+15/spacing[i,0]);ax.set_ylim(32+15/spacing[i,1],32-15/spacing[i,1]);ax.set_xticks([]);ax.set_yticks([])
            ax.set_title(title,fontsize=10.5)
            if j==0:ax.set_ylabel(('错配后移错' if ia==0 else '有可纠正动作')+'\n'+s,fontsize=10)
    fig.suptitle('模拟双灶的动作对照',fontsize=16)
    fig.text(.5,.02,'黄圈为模拟真中心，青十字为输出图上的盲搜索位置；误差取两点中较大者。\n每类按编号取第一处。右下图使用事后真值选版，仅展示生成器在该处能实现的结果。',ha='center',fontsize=9)
    fig.subplots_adjust(top=.87,bottom=.12,left=.1,right=.99,wspace=.04,hspace=.25)
    fig.savefig(BASE/'模拟双灶动作对照.png',dpi=145)
if __name__=='__main__':main()

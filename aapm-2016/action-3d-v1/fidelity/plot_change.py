from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt, font_manager
from measure import PREV,BASE,OUT,save

def read_render(folder):
    return np.load(folder/'outcomes.npz'),np.load(folder/'images.npy',mmap_mode='r')

def main():
    data=np.load(PREV/'data/scenes.npz')
    sx,sy,truth=data['sx'],data['sy'],data['xy_truth'];sites=data['site']
    orig,old=read_render(PREV/'render')
    new,newimg=read_render(BASE/'render/matched')
    controls={}
    for name in ['center','wrong','twin']:
        path=BASE/'render'/name/'outcomes.npz'
        if path.exists():controls[name]=np.load(path)
    def error(q,action):
        c=q['xy'][:,1,action]
        distances=np.linalg.norm((c[:,:,None,:]-truth[:,None,:,:])*np.c_[sx,sy][:,None,None,:],axis=-1)
        err=np.minimum(np.maximum(distances[:,0,0],distances[:,1,1]),np.maximum(distances[:,0,1],distances[:,1,0]))
        err[q['score'][:,1,action]<=-99]=np.inf
        return err
    methods={'标准':(orig,0),'旧动作':(orig,1),'新动作':(new,1),**{k:(q,1) for k,q in controls.items()}}
    err={k:error(r,a) for k,(r,a) in methods.items()}
    rs=[]
    for i,site in enumerate(sites):
        row={'病例':data['case'][i],'位置':str(site)}
        for key in err:row[key+'_误差mm']=round(err[key][i],3)
        rs.append(row)
    save('三维动作逐位置定位误差.csv',rs)
    items=[('纠正',(~(err['标准']<=3.5))&(err['新动作']<=3.5)),('移错',(err['标准']<=3.5)&(~(err['新动作']<=3.5)))]
    ex=[]
    for label,mask in items:
        idx=sorted(np.flatnonzero(mask),key=lambda i:str(sites[i]))
        if idx:ex.append((label,idx[0]))
    if not ex:ex.append(('无转变，首例',0))
    font='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
    font_manager.fontManager.addfont(font)
    plt.rcParams['font.family']=font_manager.FontProperties(fname=font).get_name()
    fig,axes=plt.subplots(len(ex),4,figsize=(9.8,2.05+2.15*len(ex)),squeeze=False)
    heads=['标准生成','旧动作','新三维动作','新动作减标准（HU）']
    for j,title in enumerate(heads):axes[0,j].set_title(title,fontsize=11)
    for row,(label,i) in enumerate(ex):
        imgs=[old[i,1,0],old[i,1,1],newimg[i,1,1]]
        for j,ax in enumerate(axes[row]):
            if j<3:
                name=list(methods)[j];q,act=methods[name]
                ax.imshow(imgs[j].T,cmap='gray',vmin=-20,vmax=160,interpolation='nearest')
                for z in truth[i]:ax.scatter(*z,marker='o',s=83,edgecolors='#ffc157',facecolors='none',lw=1.)
                for z in q['xy'][i,1,act]:ax.scatter(*z,marker='+',s=64,c='#35d8df',lw=1)
                ax.text(.97,.025,f'{err[name][i]:.1f} mm',ha='right',transform=ax.transAxes,fontsize=9,color='white',bbox={'fc':'black','alpha':.7,'pad':1})
            else:
                painter=ax.imshow((imgs[2]-imgs[0]).T,cmap='RdBu_r',vmin=-6,vmax=6,interpolation='nearest')
            ax.set_xlim(32-15/sx[i],32+15/sx[i]);ax.set_ylim(32+15/sy[i],32-15/sy[i]);ax.set_xticks([]);ax.set_yticks([])
            if j==0:ax.set_ylabel(label+'\n'+str(sites[i]),fontsize=9)
    fig.subplots_adjust(top=.83,bottom=.27,left=.12,right=.98,wspace=.045,hspace=.05)
    fig.suptitle('固定第一对候选，三维动作如何改变模拟双灶定位',fontsize=15,y=.98)
    cbar=fig.colorbar(painter,cax=fig.add_axes([.68,.17,.26,.018]),orientation='horizontal',ticks=[-6,0,6])
    cbar.ax.tick_params(labelsize=8)
    fig.text(.5,.055,'黄圈为插入的真中心，青十字为独立观察者在输出图上的盲定位。每种转变取编号最前的一处。\n三种生成图均使用同一肝窗。右列固定色标，红色表示新动作使像素变亮。',ha='center',fontsize=9)
    fig.savefig(BASE/'三维动作定位示例.png',dpi=155)
if __name__=='__main__':main()

from pathlib import Path
import csv

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np

from structure import OUT, STUDY, roi

def draw():
    with (OUT/'模板可辨逐位置.csv').open(encoding='utf-8-sig') as file:
        rows = list(csv.DictReader(file))
    eligible = {w:{r['site'] for r in rows if r['level']=='0.5' and r['eligible']=='1' and r['window']==w}
                for w in ['five','central_three']}
    site = min(eligible['five']-eligible['central_three'])
    with np.load(STUDY/'data/reference.npz') as f:
        i = list(f['site']).index(site)
        true = -f['signal'][i,:,1:-1]
        spacing = [f['sx'][i], f['sy'][i]]
        xy = f['xy_truth'][i]
        junction = f['junction_z_mm'][i]
    box, mask, disks = roi(xy, spacing)
    scale = min(true[1,2][box][d].max() for d in disks)
    signals = [true]
    for arm in ['uncoupled', 'joint']:
        image = np.load(STUDY/f'render/primary/{arm}.npy', mmap_mode='r')[i]
        signals.append(image[:1]-image)
    font = font_manager.FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
    font_manager.fontManager.addfont(font.get_file())
    plt.rcParams['font.family'] = font.get_name()
    fig, axs = plt.subplots(5,6,figsize=(10.4,8.9))
    low, high = 0., 1.4*scale
    group_x = [.31,.73]
    for c in range(6):
        for z in range(5):
            ax = axs[z,c]
            field = signals[c%3][1+c//3,z].T
            im = ax.imshow(field,cmap='magma',origin='lower',interpolation='nearest',vmin=low,vmax=high)
            if field.min() < .50*scale < field.max():
                ax.contour(field,[.50*scale],colors='#54e9dc',linewidths=.55)
            ax.set_xlim(32-10/spacing[0],32+10/spacing[0])
            ax.set_ylim(32-10/spacing[1],32+10/spacing[1])
            ax.set_xticks([])
            ax.set_yticks([])
            if c==0:
                ax.set_ylabel(['−4','−2','0','+2','+4'][z]+' mm',rotation=0,ha='right',va='center',fontsize=10)
            if z==0:
                ax.set_title(['已知插入','逐层增强','联合生成'][c%3],fontsize=10)
    fig.subplots_adjust(left=.09,right=.97,top=.835,bottom=.115,wspace=.025,hspace=.06)
    fig.suptitle('相同主切片、不同跨层结构',y=.982,fontsize=16)
    for x,g in zip(group_x,['模拟双结节','模拟血管分叉']):
        fig.text(x,.891,g,fontsize=13,ha='center')
    fig.text(.085,.079,f'{site}，真实合流点 {junction:+.2f} mm。在五层新增可辨的位置中按编号取首例。青线表示统一半峰阈值。',fontsize=9)
    fig.text(.085,.052,'像素亮度为模拟衰减强度，由同址空背景减去有插入图像得到。全图使用相同色标。',fontsize=9)
    bar = fig.colorbar(im,cax=fig.add_axes([.69,.027,.25,.012]),orientation='horizontal')
    bar.set_label('模拟衰减（HU）',fontsize=8)
    bar.ax.tick_params(labelsize=7)
    fig.savefig(OUT/'五层形态对照.png',dpi=150,bbox_inches='tight')
    plt.close(fig)

if __name__ == '__main__':
    draw()

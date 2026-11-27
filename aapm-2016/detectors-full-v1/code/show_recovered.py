"""Show original paired HU images and matched routine-dose mask contours at official slices."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.lines import Line2D
from matplotlib.patches import Circle
import nibabel as nib
import numpy as np
from candidates import components, root

font=FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
labels={'clip_universal':'CLIP 通用模型','liver_lesions':'肝病灶专用','liver_vessels':'肝血管与肿瘤'}
colors={'clip_universal':'#00e4ff','liver_lesions':'#ff922f','liver_vessels':'#81ef77'}
def read(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))

def main():
    results=root/'results'
    targets=[r for r in read(results/'17处低剂量全漏_常规剂量复测.csv') if int(r['常规剂量命中模型数'])>0]
    full_matches={(r['model'],r['lesion']):r for r in read(results/'per_lesion.csv')}
    for start in range(0,len(targets),4):
        batch=targets[start:start+4]
        fig,axs=plt.subplots(len(batch),3,figsize=(9,2.75*len(batch)+1.32),squeeze=False)
        for j,row in enumerate(batch):
            case=row['病例'];lesion=row['病灶编号']
            pos=json.loads((root/'ct'/f'{case}.json').read_text())
            k=pos['instance'].index(int(row['DICOM层号_InstanceNumber']))
            full=nib.load(root/'ct'/f'{case}.nii')
            low=nib.load(root.parent/'detectors-v1/ct'/f'{case}.nii')
            x=float(row['官方中心x像素']);y=float(row['官方中心y像素']);r=float(row['标圈半径像素'])
            half=int(np.ceil(max(37/float(full.header.get_zooms()[0]),2*r)))
            left=max(0,round(x)-half);right=min(full.shape[0],round(x)+half+1)
            top=max(0,round(y)-half);bottom=min(full.shape[1],round(y)+half+1)
            full_slice=full.dataobj[left:right,top:bottom,k].T
            for c,view in enumerate([low.dataobj[left:right,top:bottom,k].T,full_slice,full_slice]):
                ax=axs[j,c]
                ax.imshow(view,cmap='gray',vmin=-20,vmax=160,interpolation='nearest',origin='upper')
                ax.set(xticks=[],yticks=[])
                if c==2:
                    ax.add_patch(Circle((x-left,y-top),r,edgecolor='#ffe963',facecolor='none',lw=1.0,linestyle='--'))
                    for model,color in colors.items():
                        match=full_matches[model,lesion]
                        if int(match['detected']):
                            component=int(match['candidate'].rsplit('-',1)[1])
                            _,volume=components(case,model)
                            sub=volume[left:right,top:bottom,k].T==component
                            if sub.any() and not sub.all():ax.contour(sub.astype(float),levels=[.5],colors=[color],linewidths=1.2)
                            del volume
            axs[j,0].set_ylabel(lesion+'\n'+row['官方标注类型'],fontproperties=font,fontsize=11)
        for ax,title in zip(axs[0],['四分之一剂量','常规剂量','常规剂量与匹配掩膜轮廓']):
            ax.set_title(title,fontproperties=font,fontsize=12)
        handles=[Line2D([0],[0],color='#b89c18',ls='--',label='官方标圈')]
        used=[m for m in labels if any(int(full_matches[m,row['病灶编号']]['detected']) for row in batch)]
        handles.extend(Line2D([0],[0],color=colors[m],label=labels[m]) for m in used)
        fig.legend(handles=handles,loc='lower center',ncol=len(handles),prop=font,bbox_to_anchor=(.5,.008),frameon=False)
        fig.suptitle('低剂量全漏、常规剂量检出的病灶',fontproperties=font,fontsize=16,y=.985)
        fig.text(.5,.42/fig.get_figheight(),'同一标注层、同一裁剪范围，窗位 70 HU，窗宽 180 HU。',ha='center',fontproperties=font,fontsize=9)
        fig.subplots_adjust(left=.12,right=.985,top=1-.62/fig.get_figheight(),bottom=.80/fig.get_figheight(),hspace=.15,wspace=.035)
        out=results/f'recovered-pairs-{start//4+1}.png'
        fig.savefig(out,dpi=145,bbox_inches='tight',pad_inches=.12)
        plt.close(fig)
        print(out,flush=True)
if __name__=='__main__':main()

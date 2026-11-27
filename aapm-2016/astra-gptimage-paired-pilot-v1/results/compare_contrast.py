"""Descriptive display/ROI comparison at the archived Astra location, after image generation."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Rectangle
import nibabel as nib
import numpy as np

OUT = Path(__file__).resolve().parent
STUDY = OUT.parent
DATA = STUDY.parent
meta = json.loads((STUDY/'inputs/manifest.json').read_text())
assert json.loads((STUDY/'reconstruction/pair_qc.json').read_text())['comparison_pass']
case=meta['case']
files = {'raw':DATA/'detectors-v1/ct'/f'{case}.nii',
         'direct':STUDY/'reconstruction/direct/ct'/f'{case}.nii',
         'guided':STUDY/'reconstruction/guided/ct'/f'{case}.nii',
         'routine':DATA/'detectors-full-v1/ct'/f'{case}.nii'}
zh = {'raw':'原始低剂量','direct':'GPT Image 直接增强','guided':'Astra 指导增强','routine':'配对常规剂量'}
imgs = {a:nib.load(f) for a,f in files.items()}
x,y = (meta['candidate'][v] for v in ['x','y'])
yy,xx=np.ogrid[:512,:512]
sx,sy=imgs['raw'].header.get_zooms()[:2]
dist=np.hypot((xx-x)*sx,(yy-y)*sy)
disk=dist<=5
ring=(dist>=14)&(dist<=19)
rows=[]
planes={}
for arm,img in imgs.items():
    for tile in meta['panels']:
        z=tile['nifti_z']
        im=np.asanyarray(img.dataobj[:,:,z]).T
        med1,med2=[float(np.median(im[m])) for m in (disk,ring)]
        rows.append(dict(arm=arm,instance=tile['reader_z'],target_median=med1,
                    surrounding_median=med2,surrounding_minus_target=med2-med1,
                    unit='native HU' if arm in {'raw','routine'} else 'display-derived HU equivalent'))
        if tile['reader_z']==meta['candidate']['reader_z']:
            planes[arm]=im
with (OUT/'四层候选与邻近肝实质灰度差.csv').open('w',encoding='utf-8-sig',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
for arm in files:
    deltas=[v['surrounding_minus_target'] for v in rows if v['arm']==arm]
    print(arm,'planes',np.round(deltas,1),'median',round(float(np.median(deltas)),1))
font='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
if Path(font).exists():
    font_manager.fontManager.addfont(font)
    plt.rcParams['font.family'] = font_manager.FontProperties(fname=font).get_name()
else:
    plt.rcParams['font.family']='Noto Sans CJK SC'
fig,axes=plt.subplots(2,4,figsize=(10.8,6.2))
fig.subplots_adjust(left=.025,right=.975,top=.85,bottom=.093,wspace=.05,hspace=.07)
fig.text(.025,.967,'同一肝脏位置，四种输入',fontsize=16,ha='left',va='top',weight='bold')
fig.text(.025,.908,'L143 · Astra 提名层 129 · 四列采用相同肝窗（窗位 70，窗宽 180）',fontsize=9,ha='left',color='#404652')
half=32
for col,(arm,img) in enumerate(planes.items()):
    for r in range(2): axes[r,col].set_axis_off()
    top,bot=axes[:,col]
    top.imshow(img,cmap='gray',vmin=-20,vmax=160,interpolation='nearest')
    top.add_patch(Rectangle((x-half-.5,y-half-.5),half*2+1,half*2+1,fill=False,edgecolor='#45d5c8',lw=1))
    top.set_title(zh[arm],fontsize=10.5,pad=3)
    bot.imshow(img[y-half:y+half+1,x-half:x+half+1],cmap='gray',vmin=-20,vmax=160,interpolation='nearest')
    d=next(v['surrounding_minus_target'] for v in rows if v['arm']==arm and v['instance']==129)
    bot.text(.5,-.045,f'局部灰度差  {d:.1f}',ha='center',va='top',transform=bot.transAxes,fontsize=9)
fig.text(.025,.018,'下排放大上排方框。灰度差为邻近环与中心小圆的中位数之差；两幅增强图使用显示窗回写的 HU 等效值。',fontsize=8.4,color='#454951')
fig.savefig(OUT/'四组同层病灶对照.png',dpi=145,facecolor='white')
plt.close(fig)

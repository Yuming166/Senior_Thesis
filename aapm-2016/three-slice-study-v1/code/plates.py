from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Circle
from matplotlib.backends.backend_pdf import PdfPages
import nibabel as ni,numpy as np
import json,csv
root=Path(__file__).resolve().parents[1];base=root.parent;out=root/'results';font=font_manager.FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc')
def read(p):
    with p.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
marks={v['病灶编号']:v for v in read(base/'detectors-full-v1/results/逐病灶_两种剂量.csv')}
dirs=[base/'detectors-v1/ct']*3+[root/'genA/ct',root/'genB/ct',base/'detectors-full-v1/ct']
names=['低剂量 −2 mm','低剂量中心','低剂量 +2 mm','中心层生成 A','真实邻层生成 B','常规剂量中心']
def plate(ids):
    f,axes=plt.subplots(len(ids),6,squeeze=False,figsize=(12,len(ids)*1.85+1))
    for i,idx in enumerate(ids):
        m=marks[idx];c=m['病例'];x,y,r=map(float,[m['官方中心x像素'],m['官方中心y像素'],m['标圈半径像素']])
        meta=json.loads((dirs[0]/f'{c}.json').read_text());z=meta['instance'].index(int(m['DICOM层号_InstanceNumber']))
        for j,(folder,off) in enumerate(zip(dirs,[-1,0,1,0,0,0])):
            ax=axes[i,j];im=ni.load(folder/f'{c}.nii');h=max(round(25/im.header.get_zooms()[0]),int(np.ceil(r*1.5))+2)
            s=(slice(round(x)-h,round(x)+h+1),slice(round(y)-h,round(y)+h+1))
            v=np.asarray(im.dataobj[s+(z+off,)]);xx,yy=np.ogrid[s];d=np.hypot(xx-x,yy-y)
            ct=np.median(v[d<=.5*r])-np.median(v[(d>=r)&(d<=r*1.5)])
            ax.imshow(v.T,cmap='gray',vmin=-20,vmax=160,interpolation='nearest')
            ax.add_patch(Circle((h+x-round(x),h+y-round(y)),r,fill=False,lw=.85,color='#f4a545',linestyle=':' if off else '-'))
            ax.set_xticks([]);ax.set_yticks([])
            ax.text(.98,.02,f'{ct:+g} HU',ha='right',va='bottom',color='white',fontsize=9,transform=ax.transAxes,bbox=dict(facecolor='black',alpha=.65,pad=1))
            if i==0:ax.set_title(names[j],fontsize=12,fontproperties=font)
            if j==0:ax.set_ylabel(idx,fontsize=10)
    f.suptitle('相同位置、相同肝窗：三层输入、两种生成结果与常规剂量参考',fontproperties=font,fontsize=14,y=.99)
    f.text(.5,.012,'橙圈仅在出图后叠加；数字为核心减环带的局部差值（HU），不代表诊断。',ha='center',fontproperties=font,fontsize=10)
    f.subplots_adjust(left=.067,right=.99,wspace=.04,hspace=.09,top=1-.78/f.get_figheight(),bottom=.4/f.get_figheight())
    return f
ids=list(marks)
with PdfPages(out/'31处病灶_原图生成与参考.pdf') as pdf:
    for i in range(0,len(ids),6):
        f=plate(ids[i:i+6]);pdf.savefig(f,dpi=140);plt.close(f)
f=plate(['L067_5','L143_4','L291_5']);f.savefig(out/'三处示例_原图生成与参考.png',dpi=150);plt.close(f)

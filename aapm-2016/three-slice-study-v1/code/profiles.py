from pathlib import Path
import csv,json
import nibabel as ni,numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from matplotlib.font_manager import FontProperties
root=Path(__file__).resolve().parents[1];base=root.parent;out=root/'results'
def read(p):
    with p.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def write(p,rows):
    with p.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def signs(a,t):
    a=np.asarray(a);return bool(np.all(a>t) or np.all(a< -t))
def corr(a,b):
    return np.corrcoef(a,b)[0,1]
rows=[];crops={}
orig={v['病灶']:v for v in read(base/'neighbor-pilot-v1/逐灶对照.csv')}
for m in read(base/'detectors-full-v1/results/逐病灶_两种剂量.csv'):
    case=m['病例'];lesion=m['病灶编号'];x,y,r=map(float,[m['官方中心x像素'],m['官方中心y像素'],m['标圈半径像素']])
    qdir=base/'detectors-v1/ct';fdir=base/'detectors-full-v1/ct';imgs=[ni.load(d/f'{case}.nii') for d in [qdir,fdir]]
    assert imgs[0].shape==imgs[1].shape and np.allclose(imgs[0].affine,imgs[1].affine)
    loc=json.loads((qdir/f'{case}.json').read_text());floc=json.loads((fdir/f'{case}.json').read_text())
    assert loc['instance']==floc['instance'] and np.allclose(loc['z_mm'],floc['z_mm'])
    z=loc['instance'].index(int(m['DICOM层号_InstanceNumber']))
    assert np.allclose(np.diff(loc['z_mm'][z-1:z+2]),2)
    pix=imgs[0].header.get_zooms()[0]; half=max(int(np.ceil(28/pix)),int(np.ceil(1.5*r))+3)
    ix,iy=round(x),round(y)
    assert min(ix,iy)>=half and max(ix,iy)<512-half
    cubes=[np.asarray(im.dataobj[ix-half:ix+half+1,iy-half:iy+half+1,z-1:z+2],dtype=float) for im in imgs]
    xx,yy=np.ogrid[ix-half:ix+half+1,iy-half:iy+half+1]
    def extract(dx=0,dy=0):
        dist=np.hypot(xx-x-dx,yy-y-dy)
        return [np.median(c[dist<=r*.5],axis=0)-np.median(c[(dist>=r)&(dist<=r*1.5)],axis=0) for c in cubes]
    a,b=extract()
    assert np.isclose(a[1],float(orig[lesion]['低剂量中心层有符号对比HU'])) and np.isclose(b[1],float(orig[lesion]['常规剂量中心层有符号对比HU']))
    err=cubes[0]-cubes[1];dist=np.hypot(xx-x,yy-y);masked=err[(dist>=r)&(dist<=r*1.5)]
    shifts=[extract(dx,dy)[0] for dx in (-1,0,1) for dy in (-1,0,1)]
    group=orig[lesion]['分组']
    row=dict(病例=case,病灶=lesion,类型=m['官方标注类型'],分组=group,半径mm=round(float(r*pix),2),层位置mm=loc['z_mm'][z])
    for p,v in [('低剂量',a),('常规剂量',b)]:
        row.update({f'{p}_{n}HU':val for n,val in zip(['下2mm','中心','上2mm'],v)})
        row[p+'三层同号']=int(signs(v,0));row[p+'同号且各层绝对差大于5HU']=int(signs(v,5))
    row['低剂量三层同号且与常规中心同号']=int(signs(np.r_[a,b[1]],0))
    row['低剂量同号与常规中心一致_9个位移中成立次数']=sum(signs(np.r_[v,b[1]],0) for v in shifts)
    row['三层两种剂量对应位置全同号']=int(np.all(a*b>0))
    row['固定融合更接近常规中心']=int(float(orig[lesion]['单层对参考差的绝对值HU'])>float(orig[lesion]['三层对参考差的绝对值HU']))
    row['配对剂量差图环带中心与邻层相关_均值']=round(float((corr(masked[:,0],masked[:,1])+corr(masked[:,1],masked[:,2]))/2),4)
    rows.append(row);crops[lesion]=(cubes,half,r,(x-ix+half,y-iy+half),a,b)
write(out/'逐病灶三层信号.csv',rows)
grp=[]
for g in ['全部','仅常规剂量检出','低剂量已检出','两种剂量均漏']:
    v=[q for q in rows if g=='全部' or q['分组']==g];num=len(v)
    s=dict(组=g,病灶数=num)
    for key in ['低剂量三层同号','低剂量同号且各层绝对差大于5HU','低剂量三层同号且与常规中心同号','常规剂量三层同号','三层两种剂量对应位置全同号','固定融合更接近常规中心']:
        s[key]=sum(q[key] for q in v)
    s['9个位移全部同号且与常规中心同号']=sum(q['低剂量同号与常规中心一致_9个位移中成立次数']==9 for q in v)
    s['配对剂量差图邻层相关_中位数']=round(float(np.median([q['配对剂量差图环带中心与邻层相关_均值'] for q in v])),3)
    grp.append(s)
write(out/'分组三层信号.csv',grp)
font=FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc')
focus=[q['病灶'] for q in rows if q['分组']=='仅常规剂量检出']
def fig(ids,name):
    f,axes=plt.subplots(len(ids),6,figsize=(10.7,len(ids)*1.65+1),squeeze=False,facecolor='white')
    for ii,ld in enumerate(ids):
        cubes,half,r,ctr,a,b=crops[ld]
        for j,ax in enumerate(axes[ii]):
            dose,k=divmod(j,3);val=(a,b)[dose][k]
            ax.imshow(cubes[dose][:,:,k].T,cmap='gray',vmin=-20,vmax=160,interpolation='nearest')
            ax.add_patch(Circle(ctr,r,edgecolor='#f5af40',linestyle='-' if k==1 else ':',linewidth=.85,fill=False))
            ax.text(.98,.02,f'{val:+g} HU',ha='right',va='bottom',color='white',fontsize=8,transform=ax.transAxes,bbox=dict(facecolor='black',alpha=.65,pad=1))
            ax.set_xticks([]);ax.set_yticks([])
            if ii==0:ax.set_title(('低剂量','常规剂量')[dose]+' '+('−2 mm','中心','+2 mm')[k],fontproperties=font,fontsize=11)
            if j==0:ax.set_ylabel(ld,fontsize=9)
    f.suptitle('同一位置的三层 CT：中心为官方标圈，邻层虚线仅表示投影位置',fontproperties=font,fontsize=13,y=.99)
    f.text(.5,.01,'固定肝窗（窗位 70、窗宽 180 HU）；数字为中心小圆中位数减周围环带中位数。',fontproperties=font,fontsize=9,ha='center')
    f.subplots_adjust(left=.08,right=.99,wspace=.03,hspace=.07,top=1-.78/f.get_figheight(),bottom=.37/f.get_figheight())
    f.savefig(out/name,dpi=150);plt.close(f)
fig(focus,'重点七处_六图对照.png')
print(grp)
print([(q['病灶'],[q['低剂量_'+k+'HU'] for k in ['下2mm','中心','上2mm']],[q['常规剂量_'+k+'HU'] for k in ['下2mm','中心','上2mm']]) for q in rows if q['分组']=='仅常规剂量检出'])

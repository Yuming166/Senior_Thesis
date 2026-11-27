from pathlib import Path
import csv,nibabel as ni,numpy as np,json
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt,font_manager
from matplotlib.patches import Circle
r=Path(__file__).resolve().parents[1];ds=r.parents[1];out=r/'results'
def read(p):
 with p.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def write(p,rows):
 with p.open('w',encoding='utf-8-sig',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
ps=sorted((ds/'detectors-v1/ct').glob('L*.nii'));mks=read(ds/'detectors-full-v1/results/逐病灶_两种剂量.csv')
arms={'raw':ds/'detectors-v1/ct',**{s:r/s/'ct' for s in ('first','random','best','feedback','sham')},'routine':ds/'detectors-full-v1/ct'}
qcl=[];mout=[];panels={}
for p in ps:
 c=p.stem;img=ni.load(p);zv=json.loads(p.with_suffix('.json').read_text());ims={k:ni.load(v/p.name) for k,v in arms.items()}
 assert all(im.shape==img.shape and np.allclose(im.affine,img.affine,atol=1e-5) for im in ims.values())
 organ=np.asarray(ni.load(r/'organ'/(c+'.nii.gz')).dataobj); rs=read(out/(c+'_render.csv'))
 assert len(rs)==sum(organ.any(axis=(0,1)))
 sl=tuple(slice(None,None,k) for k in [3,3,2]);mask=np.asarray(organ[sl],bool)
 a={k:np.asarray(v.dataobj[sl],dtype='float32') for k,v in ims.items()}
 for k in arms:
  within=abs(a[k][mask]-a['routine'][mask]);qc=dict(病例=c,组=k,低剂量门控器官切片数=len(rs),全卷层面数=img.shape[2],全肝规则抽样平均绝对误差HU=round(float(np.mean(within)),3),全肝与首版的RMS_HU=round(float(np.sqrt(np.mean((a[k][mask]-a['first'][mask])**2))),3),错位反馈相对其自身建议的中位切片平均偏移毫米=round(float(np.median([float(q['sham_offset_mm']) for q in rs])),1))
  qcl.append(qc)
 for m in [g for g in mks if g['病例']==c]:
  x,y,rr=(float(m[k]) for k in ('官方中心x像素','官方中心y像素','标圈半径像素'));z=zv['instance'].index(int(m['DICOM层号_InstanceNumber']));rad=max(int(np.ceil(1.5*rr))+3,round(24/img.header.get_zooms()[0]));sx=(slice(round(x)-rad,round(x)+rad+1),slice(round(y)-rad,round(y)+rad+1))
  xx,yy=np.ogrid[sx];d=np.hypot(xx-x,yy-y);id=m['病灶编号'];row={'病例':c,'病灶':id,'类型':m['官方标注类型'],'标注中心是否在自动肝掩膜内':int(organ[round(x),round(y),z])}
  for k,im in ims.items():
   cut=np.asarray(im.dataobj[sx+(z,)]);val=float(np.median(cut[d<=.5*rr])-np.median(cut[(d>=rr)&(d<=1.5*rr)]));row[k+'_局部差HU']=val
   if id in ['L291_1','L291_3','L192_3']:panels[id,k]=cut.T,rad,rr,x-round(x),y-round(y),val
  mout.append(row)
write(out/'整卷图像质控.csv',qcl);write(out/'标注处生成变化.csv',mout)
font_manager.fontManager.addfont('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc');plt.rcParams['font.family']='Noto Sans CJK JP'
f,axes=plt.subplots(3,5,figsize=(11.5,7.4))
for i,id in enumerate(['L291_1','L291_3','L192_3']):
 for j,(k,title) in enumerate([('raw','低剂量原图'),('random','四次随机一版'),('feedback','定向反馈'),('sham','错位反馈'),('routine','常规剂量参考')]):
  ax=axes[i,j];pic,rad,rr,dx,dy,val=panels[id,k]
  ax.imshow(pic,cmap='gray',vmin=-20,vmax=160,interpolation='nearest');ax.add_patch(Circle((rad+dx,rad+dy),rr,fill=False,edgecolor='#f6b74e',linewidth=.85))
  ax.set_xticks([]);ax.set_yticks([])
  if i==0:ax.set_title(title)
  if j==0:ax.set_ylabel(id)
  ax.text(.97,.025,f'{val:+g} HU',color='white',fontsize=8,ha='right',transform=ax.transAxes,bbox=dict(fc='black',alpha=.65,pad=1))
f.suptitle('真实病灶：同一层、同一肝窗、不同反馈',fontsize=16)
f.text(.5,.02,'标圈仅供事后定位，增强与整例检测都未使用；数值为标圈核心与外环中位数之差。',ha='center',fontsize=10)
f.subplots_adjust(left=.05,right=.99,bottom=.06,top=.90,wspace=.04,hspace=.05);f.savefig(out/'真实病灶同窗对照.png',dpi=145);plt.close(f)
print('cases/slices/marks/in liver',len(ps),sum(q['全卷层面数'] for q in qcl if q['组']=='raw'),len(mout),sum(q['标注中心是否在自动肝掩膜内'] for q in mout))

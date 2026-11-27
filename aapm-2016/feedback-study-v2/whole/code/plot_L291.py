from pathlib import Path
import math,json,csv,gzip,time
import numpy as np,nibabel as ni
from scipy import ndimage as nd
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt,font_manager
from matplotlib.patches import Circle
root=Path(__file__).resolve().parents[1];base=root.parents[1];dest=root/'results/L291双灶整卷对照.png'
with (base/'blind-astra-v1/results/reference.csv').open(encoding='utf-8-sig') as f: refs={g['lesion']:g for g in csv.DictReader(f) if g['case']=='L291'}
meta=json.loads((base/'detectors-v1/ct/L291.json').read_text());inst=meta['instance'];zz=np.array(meta['z_mm'])
ref=[refs[x] for x in ['L291_1','L291_3']]; zs=[inst.index(int(g['instance'])) for g in ref]
X,Y=153,272;x0,x1=X-32,X+33;y0,y1=Y-30,Y+31;j0,j1=min(zs)-7,max(zs)+8
font_manager.fontManager.addfont('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc');plt.rcParams['font.family']='Noto Sans CJK JP';plt.rcParams['axes.unicode_minus']=False
dirs=[('低剂量原图',base/'detectors-v1/ct',base/'detectors-v1/runs/liver_lesions'),('拓扑定向反馈',root/'topo_fb/ct',root/'topo_fb/pred'),('镜像错位反馈',root/'topo_sham/ct',root/'topo_sham/pred'),('常规剂量参考',base/'detectors-full-v1/ct',base/'detectors-full-v1/runs/liver_lesions')]
fig,axs=plt.subplots(3,4,figsize=(13.2,9),gridspec_kw={'height_ratios':[1,1,.84]})
sx=float(ref[0]['sx']); sy=float(ref[0]['sy'])
for t,(name,cd,md) in enumerate(dirs):
 c=cd/'L291.nii';mask=md/'L291.nii.gz'
 assert c.exists() and mask.exists() and '.partial.' not in mask.name
 im=ni.load(c);pred=ni.load(mask)
 # full inflation to ensure gzip CRC/trailer valid; full array load tests CT storage as well
 with gzip.open(mask,'rb') as f:
  while f.read(1<<20):pass
 a=np.asarray(im.dataobj);v=np.asarray(pred.dataobj)
 assert np.prod(a.shape)>0 and a.shape==v.shape and np.allclose(im.affine,pred.affine,atol=.001) and set(np.unique(v))<={0,1}
 binary=v.astype(bool)
 labs=None
 if binary.any():
  bx=nd.find_objects(binary.astype('uint8'))[0];labs,_=nd.label(binary[bx],np.ones((3,3,3),bool))
 for j,z in enumerate(zs):
  ax=axs[j,t];ax.imshow(a[x0:x1,y0:y1,z].T,cmap='gray',vmin=-20,vmax=160,interpolation='nearest')
  m=binary[x0:x1,y0:y1,z].T
  if m.any() and not m.all():ax.contour(m.astype(float),[.5],colors='#38d7f2',linewidths=1)
  g=refs[['L291_1','L291_3'][j]];cx=float(g['x']);cy=float(g['y']);rr=float(g['radius']);cl=['#ffab45','#f3d85d'][j]
  ax.add_patch(Circle((cx-x0,cy-y0),rr,fill=False,color=cl,lw=.95))
  axes=np.ogrid[0:a.shape[0],0:a.shape[1]];inside=(axes[0]-cx)**2+(axes[1]-cy)**2<=rr**2
  cnt=int(binary[:,:,z][inside].sum())
  ax.text(.035,.96,f'圈内预测：{cnt} 像素',color='white',transform=ax.transAxes,fontsize=9,va='top',bbox=dict(facecolor='black',alpha=.54,pad=2))
  if j==0:ax.set_title(name,fontsize=13)
  if t==0:ax.set_ylabel(f"{g['lesion']} 代表层\nz = {zz[z]:.0f} mm",fontsize=11)
 ax=axs[2,t];zc=zz[j0:j1];extent=[(x0-X-.5)*sx,(x1-X-.5)*sx,zc[0]-1,zc[-1]+1];xx=(np.arange(x0,x1)-X)*sx
 ax.imshow(a[x0:x1,Y,j0:j1].T,cmap='gray',vmin=-20,vmax=160,aspect='equal',origin='lower',extent=extent,interpolation='nearest')
 m=binary[x0:x1,Y,j0:j1].T
 if m.any() and not m.all():ax.contour(xx,zc,m.astype(float),levels=[.5],colors='#38d7f2',linewidths=1)
 for j,g in enumerate(ref):
  ax.axhline(zz[zs[j]],lw=.65,ls=':',color=['#ffab45','#f3d85d'][j]);ax.plot((float(g['x'])-X)*sx,zz[zs[j]],'+',color=['#ffab45','#f3d85d'][j],ms=8,mew=1.1)
 if labs is not None:
  sets=[]
  for j,g in enumerate(ref):
   z=zs[j];cx=float(g['x']);cy=float(g['y']);rr=float(g['radius']);s=[np.arange(b.start,b.stop) for b in bx[:2]]
   reg=(s[0][:,None]-cx)**2+(s[1][None,:]-cy)**2<=rr**2
   li=z-bx[2].start
   sets.append(set(np.unique(labs[:,:,li][reg]))-{0} if 0<=li<labs.shape[-1] else set())
  same=bool(sets[0]&sets[1])
 else:same=False
 ax.text(.025,.04,'同一预测成分碰两圈：'+('是' if same else '否'),fontsize=8,color='white',transform=ax.transAxes,bbox=dict(facecolor='black',alpha=.65,pad=1.5))
 if t==0:ax.set_ylabel('冠状面（共同平面）\n沿 z 方向',fontsize=10)
 for ax in axs[:,t]:ax.set_xticks([]);ax.set_yticks([])
fig.suptitle('L291 相邻两处官方标注：同窗、同位置的整卷图像与冻结检测结果',fontsize=17,y=.98)
fig.text(.50,.047,'橙／黄圈：两处官方定位圈，并非病灶真实边界；蓝线：冻结肝病灶检测器二值轮廓。两目标代表层相隔 12 mm。',fontsize=10,ha='center')
fig.text(.50,.02,'冠状面十字是两中心的近似投影，非体积标注；图中相交像素和连通成分仅作形态核对，不等于正式一对一命中。窗位 70、窗宽 180 HU。',fontsize=9,ha='center',color='#555555')
fig.subplots_adjust(left=.086,right=.987,bottom=.075,top=.9,wspace=.04,hspace=.053)
tmp=dest.with_name('.L291绘图中.png');fig.savefig(tmp,dpi=155);plt.close(fig);tmp.replace(dest)
print(dest)

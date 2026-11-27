"""Check the native AtlasNet image and 3-D components after the global candidate lock."""
import csv
import hashlib
import json
from pathlib import Path

import nibabel as nib
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage

here = Path(__file__).resolve().parent
study = here.parent
data = study.parent
blue, gold, pink = '#63e5ff', '#ffc965', '#ff8ad6'
def read(path):
    with path.open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))
def fnt(size, bold=False):
    typ='Bold' if bold else 'Regular'
    return ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-'+typ+'.ttc', size,index=2)
def main():
    lock=study/'candidates/frozen.json'
    assert lock.is_file()
    freeze_sha=hashlib.sha256(lock.read_bytes()).hexdigest()
    manifest=json.loads(lock.read_text())
    for name,digest in manifest['files'].items():
        assert hashlib.sha256((lock.parent/name).read_bytes()).hexdigest()==digest
    primary=read(study/'candidates/primary.csv')
    assert len(primary)==50
    c=[r for r in primary if r['pid']=='L291']
    assert len(c)==5
    geometry=data/'detectors-v1/ct'
    marks=[r for r in read(data/'blind-astra-v1/results/reference.csv') if r['lesion'] in ('L291_1','L291_3')]
    assert len(marks)==2
    ct=nib.load(geometry/'L291.nii')
    conf=study/'inference/L291'
    mask=nib.load(conf/'segmentation.nii.gz')
    prob=nib.load(conf/'liver_lesion_probability.nii.gz')
    for im in (mask, prob):
        assert im.shape==ct.shape and np.allclose(im.affine,ct.affine,atol=1e-4,rtol=0)
    sx,sy,sz=map(float,ct.header.get_zooms()[:3])
    zz=np.array(json.loads((geometry/'L291.json').read_text())['z_mm'])
    seg=np.asanyarray(mask.dataobj)
    hard=(seg>=23)&(seg<=31)
    indexes=[np.flatnonzero(hard.any(axis=tuple(j for j in range(3) if j!=i))) for i in range(3)]
    if all(a.size for a in indexes):
        origin=np.array([a[0] for a in indexes])
        bbox=tuple(slice(a[0],a[-1]+1) for a in indexes)
        components,_=ndimage.label(hard[bbox],structure=np.ones((3,3,3),np.uint8))
    else:
        origin=np.array([0,0,0])
        components=np.zeros((1,1,1),dtype=np.int32)
    def cid(x,y,z):
        xx=np.array([x,y,z])-origin
        return int(components[tuple(xx)]) if ((xx>=0)&(xx<components.shape)).all() else 0
    positions=[]
    for r in sorted(marks,key=lambda v:v['lesion']):
        x,y=float(r['x']),float(r['y'])
        z=int(abs(zz-float(r['z_mm'])).argmin())
        assert abs(zz[z]-float(r['z_mm']))<.01
        positions.append((r['lesion'],x,y,z,float(r['radius'])))
    xy=np.mean([[x,y] for _,x,y,_,_ in positions],axis=0)
    zmid=np.mean([z for *_,z,_ in positions])
    x0=int(round(xy[0]-30/sx));x1=int(round(xy[0]+30/sx))
    y0=int(round(xy[1]-30/sy));y1=int(round(xy[1]+30/sy))
    z0=int(round(zmid-30/sz));z1=int(round(zmid+30/sz))+1
    ymid=int(round(xy[1])); half=max(1,round(3/sy))
    roi=(slice(x0,x1),slice(y0,y1),slice(z0,z1))
    p=np.asarray(prob.dataobj[roi])
    out=Image.new('RGB',(1060,490),'white');page=ImageDraw.Draw(out)
    page.text((21,11),'L291 低剂量 CT 上的两处病灶与 AtlasNet 输出',font=fnt(29,True),fill='#163a47')
    page.text((22,59),'青圈为解盲后加入的官方中心，黄色线为模型的肝病灶分割边缘，粉色十字为入选候选中心。',font=fnt(17),fill='#344953')
    res=286
    rows=[]
    def tile(image,maskpts,title,at,coords,det):
        grey=np.uint8(np.clip((image+20)/180,0,1)*255)
        bg=Image.fromarray(grey).resize((res,res),Image.Resampling.BILINEAR).convert('RGB')
        mf=np.asarray(Image.fromarray(maskpts.astype(np.uint8)).resize((res,res),Image.Resampling.NEAREST))>0
        edge=mf & ~ndimage.binary_erosion(mf,iterations=2)
        if edge.any():bg.paste(gold,(0,0,res,res),Image.fromarray(np.uint8(edge)*255))
        draw=ImageDraw.Draw(bg)
        for name,fx,fy in coords:
            xx,yy=fx*res,fy*res
            draw.ellipse((xx-6,yy-6,xx+6,yy+6),outline=blue,width=2)
            draw.text((xx+8,yy-12),name[-1],font=fnt(16,True),fill=blue)
        for rank,fx,fy in det:
            xx,yy=fx*res,fy*res
            if 0<=xx<res and 0<=yy<res:
                draw.line((xx-6,yy,xx+6,yy),fill=pink,width=2)
                draw.line((xx,yy-6,xx,yy+6),fill=pink,width=2)
                draw.text((xx+6,yy+3),str(rank),font=fnt(14,True),fill=pink)
        page.text((at,103),title,font=fnt(20,True),fill='#163a47');out.paste(bg,(at,145))
    for col,(name,x,y,z,rad) in enumerate(positions):
        ix,iy=int(round(x)),int(round(y))
        radius_mm=rad*sx
        zwin=np.flatnonzero(abs(zz-zz[z])<=max(3,min(8,radius_mm)))
        xi,yi=np.mgrid[ix-int(np.ceil(rad)):ix+int(np.ceil(rad))+1,iy-int(np.ceil(rad)):iy+int(np.ceil(rad))+1]
        disk=(xi-x)**2+(yi-y)**2<=rad**2
        dx,dy=xi[disk],yi[disk]
        ls=set();maxp=0.0; vox=0
        for k in zwin:
            inside=hard[dx,dy,k];vox+=int(inside.sum())
            if inside.any():ls.update(cid(a,b,k) for a,b in zip(dx[inside],dy[inside]))
            maxp=max(maxp,float(p[dx-x0,dy-y0,k-z0].max()))
        nearest=min(c,key=lambda r:np.linalg.norm([(float(r['x'])-x)*sx,(float(r['y'])-y)*sy,zz[int(float(r['z']))]-zz[z]]))
        nearxy=np.hypot((float(nearest['x'])-x)*sx,(float(nearest['y'])-y)*sy)
        neardz=abs(zz[int(float(nearest['z']))]-zz[z])
        rows.append(dict(病灶=name,中心层=z,中心HU=float(ct.dataobj[ix,iy,z]),中心病灶概率=float(p[ix-x0,iy-y0,z-z0]),中心硬成分=cid(ix,iy,z),容差圆柱内最大概率=maxp,容差圆柱硬阳性体素=vox,容差圆柱相交成分='|'.join(map(str,sorted(ls))),空间最近Top5序号=nearest['rank'],空间最近候选面内毫米=round(nearxy,3),空间最近候选轴向毫米=round(neardz,3)))
        txt=f'{name} · 轴位 {zz[z]:.0f} mm'
        loc=[(name,(x-x0+.5)/(x1-x0),(y-y0+.5)/(y1-y0))]
        det=[(a['rank'],(float(a['x'])-x0+.5)/(x1-x0),(float(a['y'])-y0+.5)/(y1-y0)) for a in c if int(float(a['z']))==z]
        tile(np.asarray(ct.dataobj[x0:x1,y0:y1,z]).T,hard[x0:x1,y0:y1,z].T,txt,24+350*col,loc,det)
    filtered=[(a['rank'],(float(a['x'])-x0+.5)/(x1-x0),(z1-int(float(a['z']))-.5)/(z1-z0)) for a in c if abs(float(a['y'])-ymid)<=half]
    loc=[(name,(x-x0+.5)/(x1-x0),(z1-z-.5)/(z1-z0)) for name,x,y,z,_ in positions]
    cor=hard[x0:x1,ymid-half:ymid+half+1,z0:z1].any(axis=1).T[::-1]
    tile(np.asarray(ct.dataobj[x0:x1,ymid,z0:z1]).T[::-1],cor,'冠状位 · 两个中心的投影',724,loc,filtered)
    page.text((22,447),'轴位显示本层候选。冠状位叠加中线两侧约 3 mm 的分割和候选，命中按完整三维坐标逐灶匹配。',font=fnt(16),fill='#344953')
    out.save(here/'L291低剂量双灶与AtlasNet候选.png')
    with (here/'L291两处标注的原生输出核验.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    assert hashlib.sha256(lock.read_bytes()).hexdigest()==freeze_sha
if __name__=='__main__':main()

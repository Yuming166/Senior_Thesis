"""Select outcome-blind paired control coordinates and check native registration."""
import csv
import hashlib
import json
import math
from pathlib import Path

import nibabel as nib
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage

OUT = Path(__file__).resolve().parent
BASE = OUT.parents[1]
PL = [-2, -1, 0, 1, 2]
REG = BASE / 'blind-sol-v1/results/registration.csv'
RULE = OUT / '选点预定规则.txt'
QA = OUT / 'QA'
REJECTS = OUT / '目核剔除.json'
FONT = '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'


def read(path):
    with path.open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def support(x, y, radius, sx, sy, inner=-1):
    n, m = math.ceil(radius/sx), math.ceil(radius/sy)
    i, j = np.mgrid[-n:n+1, -m:m+1]
    d = np.hypot(i*sx, j*sy)
    k = (d<=radius) & (d>inner)
    return i[k]+x, j[k]+y


def large(mask, area_px):
    ids, _ = ndimage.label(mask, structure=np.ones((3, 3), dtype=np.uint8))
    sizes = np.bincount(ids.ravel()); sizes[0]=0
    return sizes[ids] >= area_px


def measure_ring(x, y, ds, valid, raw):
    dx, dy = ds
    keep = valid[:, x+dx, y+dy]
    values = raw[:, x+dx, y+dy][keep]
    if not values.size:
        return np.nan, np.nan, 0
    middle=float(np.median(values))
    return middle, float(np.median(abs(values-middle))), int(values.size)


def open_case(c):
    lowp=BASE/'detectors-v1/ct'/f'{c}.nii'; fullp=BASE/'detectors-full-v1/ct'/f'{c}.nii'
    low, full, liver = (nib.load(p) for p in (lowp, fullp, BASE/'feedback-study-v2/whole/organ'/f'{c}.nii.gz'))
    for image in (full, liver):
        assert low.shape==image.shape and np.allclose(low.affine, image.affine, atol=0.001)
    meta = json.loads(lowp.with_suffix('.json').read_text()); ref_meta=json.loads(fullp.with_suffix('.json').read_text()); assert np.allclose(meta['z_mm'],ref_meta['z_mm'],atol=.001)
    return low, full, np.asarray(liver.dataobj, dtype=bool), meta


def pool(site, refs, previous, low, full, liver, meta, reg, rejected):
    x, y = int(site['x']), int(site['y'])
    sx, sy = float(site['sx']), float(site['sy']); rad = float(site['radius'])*sx
    assert np.allclose(low.header.get_zooms()[:2], (sx,sy)) and np.isclose(sx,sy)
    zmm = float(site['z_mm']); ii=np.where(np.isclose(meta['z_mm'], zmm, atol=1e-4, rtol=0))[0]; assert len(ii)==1
    z=int(ii[0]); assert meta['instance'][z]==int(site['instance']) and abs((low.affine@np.array([x,y,z,1.]))[2]-zmm)<.001
    assert reg['matched_z']==reg['plausible_z']==site['z']; assert float(reg['red_ring_fraction'])>=.58 and float(reg['ncc'])>.94
    slab = slice(z-2, z+3); take=lambda a: np.moveaxis(np.asarray(a[:,:,slab]), -1, 0)
    raw=take(low.dataobj).astype(np.float32); masks=take(liver)
    edges=np.stack([ndimage.distance_transform_edt(m, sampling=(sx,sy)) for m in masks]); valid=np.empty_like(masks)
    grads=[]; smooth=[]; medians=[]
    for i, (im,mask,edge) in enumerate(zip(raw,masks,edges)):
        sm=ndimage.gaussian_filter(im, (1.6/sx,1.6/sy)); middle=np.median(sm[edge>3]); diff=abs(sm-middle)
        gx, gy=np.gradient(sm, sx,sy); g=np.hypot(gx,gy)
        valid[i]=(edge>1)&(diff<=24); grads.append(g); smooth.append(sm); medians.append(middle)
    eligible=np.min(edges,axis=0)>rad+1
    gx,gy=np.ogrid[:eligible.shape[0],:eligible.shape[1]]
    for other in refs:
        rr=float(other['radius'])*float(other['sx']); dz=np.min(abs(np.asarray(meta['z_mm'])[slab]-float(other['z_mm'])))
        if dz <= rr+8:
            eligible &= np.hypot((gx-int(other['x']))*sx,(gy-int(other['y']))*sy)>rad+rr+12
    for other in previous:
        if abs(z-other['z'])<=4:
            eligible &= np.hypot((gx-other['sham_x'])*sx,(gy-other['sham_y'])*sy)>rad+other['radius_mm']+12
    eligible &= (gx%2==0) & (gy%2==0)
    if site['lesion']=='L291_8' and rejected.get(site['lesion']):
        # Axial raw CT gate after the first-ranked contralateral site was rejected.
        eligible &= (gx>=188) & (gy<=185)
    ring=support(0,0,rad+7,sx,sy,rad+2); tmed,tmad,tn=measure_ring(x,y,ring,valid,raw)
    assert tn
    skiplist=rejected.get(site['lesion'],[])
    stages=[(24,10),(30,12),(36,15),(42,18),(48,20)]
    for review_distance in [max(5,rad),3.]:
        for hu_limit,grad_limit in stages:
            structures=np.stack([large(mask & (abs(sm-middle)>hu_limit),5/(sx*sy)) | large(mask & (g>grad_limit),5/(sx*sy)) for mask,sm,middle,g in zip(masks,smooth,medians,grads)])
            if hu_limit==24: original_structures=structures
            unsafe=structures.any(0); safe_dist=ndimage.distance_transform_edt(~unsafe,sampling=(sx,sy))
            candidates=[]
            for a,b in np.argwhere(eligible & (safe_dist>rad+1)):
                a,b=int(a),int(b); dist=math.hypot((a-x)*sx,(b-y)*sy)
                med,mad,nn=measure_ring(a,b,ring,valid,raw)
                if nn:
                    score=dist/35+abs(edges[2,x,y]-edges[2,a,b])/5+abs(tmed-med)/6+abs(tmad-mad)/4
                    candidates.append((score,a,b,dist,med,mad,nn))
            candidates.sort()
            for idx,(score,a,b,dist,med,mad,nn) in enumerate(candidates):
                if all(math.hypot((a-d['x'])*sx,(b-d['y'])*sy)>=review_distance for d in skiplist): break
            else: continue
            break
        else: continue
        break
    else: raise ValueError(f"No acceptable candidate for {site['lesion']}")
    point=dict(id=site['lesion'],x=float(x),y=float(y),z=z,radius_mm=rad,planes=PL,sham_x=a,sham_y=b)
    u,v=support(a,b,rad,sx,sy); tu,tv=support(x,y,rad,sx,sy)
    assert masks[:,u,v].all() and not unsafe[u,v].any()
    details=dict(case=site['case'],lesion=site['lesion'],diagnosis=site['diagnosis'],x=x,y=y,sham_x=a,sham_y=b,z_native=z,z_mm=zmm,instance=meta['instance'][z],official_viewer_slice=site['official_viewer_slice'],official_radius_px=float(site['radius']),sx_mm=sx,sy_mm=sy,radius_mm=rad,plane_offsets='-2|-1|0|1|2',slice_step_mm=float(low.header.get_zooms()[2]),distance_mm=dist,true_center_edge_mm=edges[2,x,y],sham_center_edge_mm=edges[2,a,b],sham_min_across5_center_edge_mm=edges[:,a,b].min(),true_roi_liver_fraction=masks[:,tu,tv].mean(),sham_roi_liver_fraction=masks[:,u,v].mean(),true_ring_median_HU=tmed,sham_ring_median_HU=med,true_ring_MAD_HU=tmad,sham_ring_MAD_HU=mad,true_ring_count=tn,sham_ring_count=nn,sham_smoothed_gradient_95th_HU_per_mm=np.percentile(np.asarray(grads)[:,u,v],95),sham_center_to_excluded_structure_mm=safe_dist[a,b],review_rejection_spacing_mm=review_distance,allowed_HU_deviation=hu_limit,allowed_gradient_HU_per_mm=grad_limit,original_flag_fraction_max_plane=original_structures[:,u,v].mean(axis=1).max(),candidate_count=len(candidates),selected_rank=idx+1,score=score,registration_ring_fraction=reg['red_ring_fraction'],registration_NCC=reg['ncc'],registration_screenshot=reg['screenshot'])
    fullraw=take(full.dataobj).astype(np.float32)
    return point,details,raw,fullraw,masks


def make_qa(p, d, low, full, masks):
    width,height=1196,766
    sheet=Image.new('RGB',(width,height),'#17232e'); draw=ImageDraw.Draw(sheet)
    titlefont=ImageFont.truetype(FONT,23); labelfont=ImageFont.truetype(FONT,17); small=ImageFont.truetype(FONT,15)
    tcolor='#ffb059'; ccolor='#51e1d5'; ink='#ecf0f0'; muted='#bdc9cc'
    draw.text((16,8),f"{p['id']}  |  五层背景配对复核",font=titlefont,fill=ink)
    draw.text((16,47),f"中心层 {p['z']}   ·   z = {d['z_mm']:g} mm   ·   两圈半径 {p['radius_mm']:.2f} mm   ·   窗宽 160 / 窗位 75 HU",font=labelfont,fill=muted)
    radius=d['official_radius_px']; x,y,aa,bb=[int(p[k]) for k in ('x','y','sham_x','sham_y')]
    def display(im):return Image.fromarray((np.clip((im.T+5)/160,0,1)*255).astype('uint8')).convert('RGB')
    side=140; start=473
    draw.text((16,84),'常规剂量中心层',fill=ink,font=labelfont)
    comb=display(full[2]); bbx=(0,36,440,460); comb=comb.crop(bbx); di=ImageDraw.Draw(comb)
    for xp,yp,color in [(x,y,tcolor),(aa,bb,ccolor)]:
        xp-=bbx[0];yp-=bbx[1];di.ellipse((xp-radius,yp-radius,xp+radius,yp+radius),outline=color,width=1)
        s=1 if xp<230 else -1; di.line((xp+s*(radius+2),yp,xp+s*(radius+10),yp),fill=color,width=2)
    sheet.paste(comb,(16,114)); draw.text((18,550),'橙圈  官方病灶',font=labelfont,fill=tcolor); draw.text((185,550),'青圈  同层未标注肝实质',font=labelfont,fill=ccolor)
    htx=[f"原生中心      病灶 ({x}, {y})   对照 ({aa}, {bb})",f"中心距肝缘   {d['true_center_edge_mm']:.1f} / {d['sham_center_edge_mm']:.1f} mm",f"背景环中位   {d['true_ring_median_HU']:.0f} / {d['sham_ring_median_HU']:.0f} HU",f"背景环 MAD  {d['true_ring_MAD_HU']:.0f} / {d['sham_ring_MAD_HU']:.0f} HU",f"五层圈内肝占比  {d['true_roi_liver_fraction']:.1%} / {d['sham_roi_liver_fraction']:.1%}"]
    for i,t in enumerate(htx):draw.text((18,586+30*i),t,font=small,fill=muted)
    for i,of in enumerate(PL):draw.text((start+i*(side+2)+36,82),f"{of:+d} 层",font=labelfont,fill=ink)
    for row,(typ,images,xp,yp,color) in enumerate([('病灶 · 低剂量',low,x,y,tcolor),('病灶 · 常规剂量',full,x,y,tcolor),('对照 · 低剂量',low,aa,bb,ccolor),('对照 · 常规剂量',full,aa,bb,ccolor)]):
        top=108+row*163; draw.text((start,top),typ,font=small,fill=color)
        for i,im in enumerate(images):
            # Identical zoom for all four rows of each pair; outer ticks leave the ROI interior visible.
            hw=math.ceil(max(18,2.2*p['radius_mm'])/d['sx_mm']); box=(xp-hw,yp-hw,xp+hw+1,yp+hw+1)
            fg=display(im).crop(box).resize((side,side),Image.Resampling.BILINEAR); fd=ImageDraw.Draw(fg); sc=side/(2*hw+1); c=(side-1)/2; rr=radius*sc
            for xx,yy in ((-1,0),(1,0),(0,-1),(0,1)):
                fd.line((c+xx*(rr+1),c+yy*(rr+1),c+xx*(rr+6),c+yy*(rr+6)),fill=color,width=2)
            sheet.paste(fg,(start+i*(side+2),top+23))
    sheet.save(QA/(p['id']+'.png'))


def main():
    QA.mkdir(exist_ok=True)
    refs=read(BASE/'blind-astra-v1/results/reference.csv'); register={s['lesion']:s for s in read(REG)}
    ids=sorted((r['case'],r['lesion']) for r in read(BASE/'hu-agent-paired-v3/evaluation/逐病灶归因.csv') if r['routine_recoverable']=='1')
    assert len(ids)==7
    rejections=json.loads(REJECTS.read_text()) if REJECTS.exists() else {}
    cases={}; table=[]
    for c in sorted({c for c,l in ids}):
        imgs=open_case(c); cases[c]=[]; cr=[r for r in refs if r['case']==c]
        for case,ident in ids:
            if case!=c:continue
            site=next(s for s in cr if s['lesion']==ident)
            p,d,l,f,m=pool(site,cr,cases[c],*imgs,register[ident],rejections)
            print(ident,p['sham_x'],p['sham_y'],d['candidate_count'],flush=True); cases[c].append(p); table.append(d);make_qa(p,d,l,f,m)
    (OUT/'待复核位置.json').write_text(json.dumps(dict(cases=cases),indent=2,ensure_ascii=False)+'\n')
    with (OUT/'待复核位置.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(table[0]));w.writeheader();w.writerows([{k:(round(float(v),5) if isinstance(v,(float,np.floating)) else v) for k,v in r.items()} for r in table])

if __name__=='__main__':main()

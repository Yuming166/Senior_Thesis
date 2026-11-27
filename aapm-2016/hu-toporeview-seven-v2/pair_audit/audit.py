"""Independent native-grid component reconstruction for four specific lesion endpoints."""
import csv
import json
import math
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import ndimage
from scipy.optimize import linear_sum_assignment
from PIL import Image, ImageDraw, ImageFont

OUT=Path(__file__).resolve().parent
STUDY=OUT.parent
DATA=STUDY.parent
V2=DATA/'hu-contour-seven-v2'
ARMS=('old','previous','review')
PRE=DATA/'hu-postreview-seven-v1'
MODELS={'liver_lesions':1,'clip_universal':1,'liver_vessels':2}
PAIR=('L291_1','L291_3')
STRUCTURE=np.ones((3,3,3),np.uint8)

def read(path):
    with path.open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))

def write(name,rows):
    temp=(OUT/name).with_suffix('.tmp')
    with temp.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)
    temp.replace(OUT/name)

refs={g['lesion']:g for g in read(DATA/'blind-astra-v1/results/reference.csv')}
def source(arm):
    return {'old':V2,'previous':PRE,'review':STUDY}[arm]

def stored_arm(arm):
    return 'review' if arm=='previous' else arm

def z_positions(case):
    return np.array(json.loads((DATA/'detectors-v1/ct'/f'{case}.json').read_text())['z_mm'])

def mask_path(arm,case,model):
    return source(arm)/'cad/runs'/stored_arm(arm)/model/f'{case}.nii.gz'

def image_path(arm,case):
    return source(arm)/'generator'/f'{case}-{stored_arm(arm)}.nii.gz'

def atlas(arm,case,model):
    path=mask_path(arm,case,model)
    im=nib.load(path)
    mask=(np.asarray(im.dataobj)==MODELS[model])
    shape=mask.shape
    sx,sy,sz=map(float,im.header.get_zooms()[:3])
    zz=z_positions(case)
    active=[np.flatnonzero(mask.any(axis=tuple(j for j in range(3) if j!=k))) for k in range(3)]
    if any(len(i)==0 for i in active):
        return {},{},shape
    origin=np.array([i[0] for i in active])
    bb=tuple(slice(i[0],i[-1]+1) for i in active)
    labeled,n=ndimage.label(mask[bb],STRUCTURE)
    del mask
    comps={}
    for i,box in enumerate(ndimage.find_objects(labeled),1):
        coords=np.column_stack(np.where(labeled[box]==i))+origin+np.array([s.start for s in box])
        levels,counts=np.unique(coords[:,2],return_counts=True)
        best=levels[counts==counts.max()]
        z=best[(len(best)-1)//2]
        x,y=coords[coords[:,2]==z,:2].mean(axis=0)
        comps[i]=dict(x=x,y=y,z=z,zmm=zz[z],volume=round(len(coords)*sx*sy*sz,2),
                      vox=np.ravel_multi_index(coords.T,shape),xyz=coords)
    ids=list(comps);gold=[g for g in refs.values() if g['case']==case]
    cost=np.full((len(ids),len(gold)),1e4)
    for j,g in enumerate(gold):
        for row,number in enumerate(ids):
            p=comps[number]
            normxy=math.hypot(p['x']-float(g['x']),p['y']-float(g['y']))/float(g['radius'])
            normz=abs(p['zmm']-float(g['z_mm']))/min(8,max(3,float(g['radius'])*float(g['sx'])))
            if normxy<=1 and normz<=1:cost[row,j]=math.hypot(normxy,normz)
    matches={ids[i]:gold[j]['lesion'] for i,j in zip(*linear_sum_assignment(cost)) if cost[i,j]<100}
    return comps,matches,shape

def errors(comp,ref):
    g=refs[ref]
    xy=math.hypot((comp['x']-float(g['x']))*float(g['sx']),(comp['y']-float(g['y']))*float(g['sy']))
    z=abs(comp['zmm']-float(g['z_mm']))
    return tuple(round(x,4) for x in (xy,z,math.hypot(xy,z)))

def compare(arms):
    masks={}
    loc=[]
    overlaps=[]
    for case,names in [('L067',('L067_4',)),('L291',('L291_1','L291_3','L291_5'))]:
        zz=z_positions(case)
        for arm in arms:
            for model in MODELS:
                comps,matched,shape=atlas(arm,case,model)
                if case=='L291' and model=='liver_lesions':masks[arm]=(comps,matched,shape)
                inv={v:k for k,v in matched.items()}
                for lid in names:
                    number=inv.get(lid)
                    g=refs[lid]
                    given=(int(g['x']),int(g['y']),int(np.abs(zz-float(g['z_mm'])).argmin()))
                    flat=np.ravel_multi_index(given,shape)
                    center_any=any(flat in comp['vox'] for comp in comps.values())
                    if number is None:
                        loc.append(dict(case=case,lesion=lid,arm=arm,model=model,matched_component='',volume_mm3='',max_area_plane_z_mm='',xy_error_mm='',z_error_mm='',dist3d_mm='',matched_component_contains_center=0,any_component_contains_center=int(center_any)))
                    else:
                        comp=comps[number]
                        xye,ze,de=errors(comp,lid)
                        loc.append(dict(case=case,lesion=lid,arm=arm,model=model,matched_component=number,volume_mm3=comp['volume'],max_area_plane_z_mm=comp['zmm'],xy_error_mm=xye,z_error_mm=ze,dist3d_mm=de,matched_component_contains_center=int(flat in comp['vox']),any_component_contains_center=int(center_any)))
    old,old_pairs,_=masks['old']
    for arm in arms:
        comps,pairs,_=masks[arm]
        for i,lid in old_pairs.items():
            if lid not in PAIR:continue
            total=0
            for j,c in comps.items():
                shared=len(np.intersect1d(old[i]['vox'],c['vox'],assume_unique=True))
                if not shared:continue
                total+=shared
                xye,ze,de=errors(c,lid)
                overlaps.append(dict(arm=arm,old_reference=lid,old_component=i,old_volume_mm3=old[i]['volume'],component=j,overlap_voxels=shared,volume_mm3=c['volume'],scored_as=pairs.get(j,''),maximum_axial_z_mm=c['zmm'],xy_error_mm=xye,z_error_mm=ze))
            if not total:
                overlaps.append(dict(arm=arm,old_reference=lid,old_component=i,old_volume_mm3=old[i]['volume'],component='',overlap_voxels=0,volume_mm3='',scored_as='',maximum_axial_z_mm='',xy_error_mm='',z_error_mm=''))
    return loc,overlaps,masks

def verify(rows):
    for arm in {r['arm'] for r in rows}:
        table=read(source(arm)/'cad/results/per_lesion.csv')
        book={(r['model'],r['lesion']):r for r in table if r['arm']==stored_arm(arm)}
        for r in rows:
            if r['arm']!=arm:continue
            gold=book[r['model'],r['lesion']]
            live=r['matched_component']
            assert (r['case']+'-'+str(live) if live else '')==gold['candidate'],r
            assert int(gold['mask_covers_reference_center'])==r['any_component_contains_center'],r

def bridge_layers(masks,overlaps):
    """Count tumor voxels in the gap defined by the two old, originally separate masks."""
    zmap=z_positions('L291')
    old,matched,_=masks['old']
    groups=[old[i]['xyz'][:,2] for i,l in matched.items() if l in PAIR]
    groups.sort(key=lambda g:g.min())
    gap=np.arange(groups[0].max()+1,groups[1].min())
    assert gap.size
    rows=[]
    for arm in masks:
        comps,matched,_=masks[arm]
        number={r['component'] for r in overlaps if r['arm']==arm and r['component']}
        voxels=np.concatenate([comps[i]['xyz'] for i in number])
        for z in gap:
            n=int((voxels[:,2]==z).sum())
            rows.append(dict(arm=arm,native_z=int(z),z_mm=zmap[z],overlapping_component_ids='|'.join(map(str,sorted(number))),tumor_voxels_in_reference_gap=n))
    return rows

def figure(masks,rows):
    out=Image.new('RGB',(1030,695),'#ffffff')
    pen=ImageDraw.Draw(out)
    def text(x,y,msg,size,color='#18373e',bold=False):
        name='Bold' if bold else 'Regular'
        font=ImageFont.truetype(f'/usr/share/fonts/opentype/noto/NotoSansCJK-{name}.ttc',size,index=2)
        pen.text((x,y),msg,font=font,fill=color)
    text(24,9,'L291 的两处转移灶有无被检测器分开？',30,bold=True)
    text(24,56,'同一冠状切面，中央白色十字标示两个投影位置。下排叠加肝病灶模型的局部三维分割投影。',18)
    case='L291';titles={'old':'旧保护参照','previous':'上一轮生成后复核','review':'本轮 HU 与三维分界复核'}
    colors={'L291_1':'#4de1e6','L291_3':'#ffbf4b','unmatched':'#ee8aa8'}
    zz=z_positions(case)
    x0,x1,cy=133,173,272
    zc=round(np.mean([np.argmin(abs(zz-float(refs[k]['z_mm']))) for k in PAIR]))
    z0,z1=zc-9,zc+10
    w,h=168,216  # 29.7 × 38 mm at the same magnification
    gap={r['arm']:r for r in bridge_layers(masks,rows)}
    assert len({r['z_mm'] for r in gap.values()})==1
    for idx,arm in enumerate(ARMS):
        x=65+335*idx;yraw=133;ymask=362
        text(x-11,89,titles[arm],23,bold=True)
        comps,pairs,shape=masks[arm]
        v=np.asarray(nib.load(image_path(arm,case)).dataobj[x0:x1,cy,z0:z1],dtype=np.float32)
        gray=np.uint8(np.clip((v.T[::-1]+20)*(255/180),0,255))
        tile=Image.fromarray(gray).resize((w,h),Image.Resampling.BILINEAR).convert('RGB')
        mask_tile=tile.copy()
        involved=[r for r in rows if r['arm']==arm and r['component']]
        for j in set(r['component'] for r in involved):
            c=comps[j];coords=c['xyz']
            visible=(coords[:,0]>=x0)&(coords[:,0]<x1)&(abs(coords[:,1]-cy)<=13)&(coords[:,2]>=z0)&(coords[:,2]<z1)
            xx,yy,zzpix=coords[visible].T
            if len(xx)==0:continue
            plane=np.zeros((z1-z0,x1-x0),np.uint8)
            plane[z1-1-zzpix,xx-x0]=255
            expanded=np.asarray(Image.fromarray(plane).resize((w,h),Image.Resampling.NEAREST))>0
            edge=expanded&~ndimage.binary_erosion(expanded,iterations=2)
            region=Image.fromarray(edge.astype('uint8')*255)
            mask_tile.paste(colors.get(pairs.get(j,''),colors['unmatched']),(0,0,w,h),region)
        for sticker in [tile,mask_tile]:
            local=ImageDraw.Draw(sticker)
            for k in PAIR:
                g=refs[k];px=round((float(g['x'])-x0+.5)*w/(x1-x0));zi=int(abs(zz-float(g['z_mm'])).argmin())
                py=round((z1-1-zi+.5)*h/(z1-z0))
                local.line((px-3,py,px+3,py),fill='white');local.line((px,py-3,px,py+3),fill='white')
                local.text((px+6,py-7),k[-1],font=ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',14),fill='white')
        out.paste(tile,(x,yraw));out.paste(mask_tile,(x,ymask))
        hits=[k for k in PAIR if k in set(pairs.values())]
        text(x-8,588,'独立命中 '+str(len(hits))+'/2 处',21,bold=True)
        text(x-8,616,f"间隔层分割 {gap[arm]['tumor_voxels_in_reference_gap']} 个体素",15)
    text(24,635,'青色和黄色分别对应匹配第 1 灶和第 3 灶的检测成分。各幅均采用窗位 70 HU、窗宽 180 HU。',17)
    text(24,663,'连接依据三维分割的26邻域判定。仅凭投影和检测连通性无法认定原始病理结构融合。',16)
    out.save(OUT/'L291相邻转移灶三维分界复核.png')

def main():
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--reference-only',action='store_true')
    args=parser.parse_args()
    arms=ARMS[:2] if args.reference_only else ARMS
    loc,rows,ms=compare(arms)
    verify(loc)
    if not args.reference_only:
        write('双灶原生成分对应.csv',rows)
        write('关键病灶定位与中心覆盖.csv',loc)
        write('旧保护两灶之间断层的肿瘤掩膜体素.csv',bridge_layers(ms,rows))
        figure(ms,rows)
    for r in loc:
        if (r['lesion']=='L067_4' and r['model']!='liver_vessels') or (r['lesion']=='L291_5' and r['model']=='clip_universal'):
            print(r,flush=True)
    print(rows,flush=True)
if __name__=='__main__':main()

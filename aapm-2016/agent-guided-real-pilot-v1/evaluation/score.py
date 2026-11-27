"""Open reference data only after the control protocol is frozen, and audit the end-to-end demo."""
import csv
import hashlib
import json
from pathlib import Path
import sys
import nibabel as nib
import numpy as np
from PIL import Image, ImageDraw, ImageFont

P=Path(__file__).resolve().parents[1]
BASE=P.parent
def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def write(name,rows):
    with (P/'evaluation'/name).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader();w.writerows(rows)
def contrast(im,x,y,r):
    yy,xx=np.ogrid[:im.shape[0],:im.shape[1]]
    rad=(xx-x)**2+(yy-y)**2
    ma=rad<=max(2,round(.55*r))**2
    ring=(rad>=int(np.ceil(1.30*r))**2)&(rad<=round(2.05*r)**2)
    return float(im[ring].mean()-im[ma].mean())
def main():
    digest_map=json.loads((P/'freeze.json').read_text())
    for name,hashed in digest_map.items():
        assert digest(P/name)==hashed, name
    ctl=json.loads((P/'control.json').read_text())['cases']
    outcomes=[]; controls=[]; zones=[]; figures=[]
    with (BASE/'pilot/selected.csv').open(encoding='utf-8-sig') as f:
        truth_rows=list(csv.DictReader(f))
    for alias,reg in ctl.items():
        with np.load(P/'input'/f'{alias}.npz') as d:
            raw=d['low'][1:6];case=str(d['case']);k=int(d['center_index']);inst=int(d['instance'])
            sx,sy=float(d['sx']),float(d['sy'])
            center_z=float(d['z_mm'])
        ct=BASE/'detectors-full-v1/ct'
        geom=json.loads((ct/f'{case}.json').read_text())
        assert geom['instance'][k]==inst and abs(geom['z_mm'][k]-center_z)<.01
        ref=nib.load(ct/f'{case}.nii')
        reference=np.asarray(ref.dataobj[:,:,k-2:k+3],dtype=np.float32).transpose(2,1,0)
        standard=np.load(P/'render'/f'{alias}-standard.npy')
        guided=np.load(P/'render'/f'{alias}-guided.npy')
        assert standard.shape==guided.shape==raw.shape==reference.shape==(5,512,512)
        assert all(np.isfinite(x).all() for x in [raw,reference,standard,guided])
        marks=[r for r in truth_rows if r['case']==case and int(r['instance'])==inst]
        delta=guided-standard
        yy,xx=np.ogrid[:512,:512]
        mask=np.zeros_like(delta,dtype=bool)
        for j,c in enumerate(reg):
            x,y=c['x'],c['y'];rad=c['radius_mm']
            d2=((xx-x)*sx)**2+((yy-y)*sy)**2
            for iz in c['planes']: mask[int(iz)+2]|=d2<=rad**2
            matches=[r['lesion'] for r in marks if 0 in c['planes'] and np.hypot(int(r['x'])-x,int(r['y'])-y)<=float(r['radius'])]
            controls.append(dict(alias=alias,region=j+1,action=c['action'],x=x,y=y,radius_mm=rad,planes=','.join(map(str,c['planes'])),central_official_marks='|'.join(matches)))
        for r in marks:
            x,y,rad=int(r['x']),int(r['y']),float(r['radius'])
            hit=[c['action'] for c in reg if 0 in c['planes'] and np.hypot(c['x']-x,c['y']-y)<=rad]
            covered=[c['action'] for c in reg if 0 in c['planes'] and np.hypot((c['x']-x)*sx,(c['y']-y)*sy)<=c['radius_mm']]
            vals=[contrast(im[2],x,y,rad) for im in [raw,standard,guided,reference]]
            outcomes.append(dict(alias=alias,lesion=r['lesion'],official_category=r['dx'],instruction_centers_within_mark='|'.join(hit),official_center_under_instruction='|'.join(covered),
                                 raw_HU=round(vals[0],3),standard_HU=round(vals[1],3),guided_HU=round(vals[2],3),routine_HU=round(vals[3],3),
                                 absolute_reference_error_change_HU=round(abs(vals[2]-vals[3])-abs(vals[1]-vals[3]),3)))
            figures.append((r['lesion'],x,y,[im[2] for im in [raw,standard,guided,reference]],vals))
        outside=float(np.abs(delta[~mask]).max()) if (~mask).any() else 0
        assert outside < .06, (alias,outside)
        zones.append(dict(alias=alias,case=case,regions=len(reg),reference_marks_on_center=len(marks),
                          max_change_inside_HU=round(float(np.max(np.abs(delta[mask]))) if mask.any() else 0,4),
                          mean_change_inside_HU=round(float(np.mean(np.abs(delta[mask]))) if mask.any() else 0,4),
                          max_change_outside_HU=round(outside,4)))
    write('病灶灰度差.csv',outcomes)
    if controls:write('指令对照标注.csv',controls)
    write('改动范围.csv',zones)
    ft='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
    def font(n):return ImageFont.truetype(ft,n,index=2)
    w,h=900,133+len(figures)*195+48
    canvas=Image.new('RGB',(w,h),'white'); draw=ImageDraw.Draw(canvas)
    draw.text((22,10),'同一病灶中心的生成结果与事后参考',font=font(27),fill='#174746')
    draw.text((22,51),'固定显示窗（窗位 70 / 窗宽 180），黄线指官方位置。数值为周围环带减病灶中心的平均 HU。',font=font(15),fill='#354345')
    for j,label in enumerate(['原始低剂量','通用生成','意见引导生成','常规剂量']):
        draw.text((145+185*j,92),label,font=font(20),fill='#25373b')
    for i,(name,x,y,ims,vals) in enumerate(figures):
        y0=128+195*i
        draw.text((15,y0+65),name,font=font(15),fill='#25373b')
        for j,(im,val) in enumerate(zip(ims,vals)):
            xx0=145+185*j
            tile=Image.fromarray(np.clip((im[y-32:y+32,x-32:x+32]+20)*255/180,0,255).astype('uint8')).resize((147,147),Image.Resampling.NEAREST).convert('RGB')
            small=ImageDraw.Draw(tile)
            for d in [-1,1]:
                small.line((74+17*d,74,74+24*d,74),fill='#f8ca4e',width=1)
                small.line((74,74+17*d,74,74+24*d),fill='#f8ca4e',width=1)
            canvas.paste(tile,(xx0,y0))
            draw.text((xx0+35,y0+150),f'{val:.1f} HU',font=font(17),fill='#25373b')
    draw.text((22,h-40),'同一冻结模型和随机噪声。该图只用于局部实验核对。',font=font(15),fill='#354345')
    canvas.save(P/'evaluation/同位置对照.png')
if __name__=='__main__':main()

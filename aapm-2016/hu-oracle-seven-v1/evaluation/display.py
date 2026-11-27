"""Aligned CT panels for the three predeclared residual misses."""
from paired_results import data,root,prior,out,read,study_sites
import csv
import json
import nibabel as nib
import numpy as np
from PIL import Image,ImageDraw,ImageFont

records={r['lesion']:r for r in read(out/'七处逐病灶命中.csv')}
metrics={r['lesion']:r for r in read(out/'配对五层HU.csv') if r['place']=='target' and r['offset']=='0'}
pending={k for k,g in records.items() if not g['baseline']}
assert pending=={'L067_4','L096_3','L143_4'}
canvas=Image.new('RGB',(1136,742),'white');draw=ImageDraw.Draw(canvas)
face='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
def text(x,y,t,sz,color='#213d42'):
    draw.text((x,y),t,font=ImageFont.truetype(face,sz,index=2),fill=color)
text(25,10,'无引导增强仍漏检的三个位置',31)
text(25,58,'同一层、同一窗（窗位 70 / 窗宽 180）。图下注明肝内环带减核心的 HU 差，以及三模型是否命中。',17)
columns=[('low','原始低剂量'),('baseline','无引导生成'),('target_strong','靶点强保护'),('target_weak','靶点弱备选'),('routine','常规剂量')]
for j,(k,title) in enumerate(columns):text(161+195*j,104,title,20)
labels={'L067_4':'良性囊肿','L096_3':'血管瘤','L143_4':'转移灶'}
for i,(case,sites) in enumerate((c,[s for s in ss if s['id'] in pending]) for c,ss in sorted(study_sites().items()) if any(s['id'] in pending for s in ss)):
    s=sites[0];g=records[s['id']];m=metrics[s['id']];dy=145+192*i
    files={'low':data/'detectors-v1/ct'/f'{case}.nii','routine':data/'detectors-full-v1/ct'/f'{case}.nii',
           'baseline':prior/'generator'/f'{case}-baseline.nii.gz',
           **{a:root/'generator'/f'{case}-{a}.nii.gz' for a in ['target_strong','target_weak']}}
    text(25,dy+50,s['id'],20);text(25,dy+79,labels[s['id']],17)
    x,y=round(s['x']),round(s['y']);z=s['z']
    for j,(k,title) in enumerate(columns):
        img=nib.load(files[k]);sx,sy=img.header.get_zooms()[:2]
        half=max(16,int(np.ceil(2.5*s['radius_mm']/sx)))
        a=np.asarray(img.dataobj[x-half:x+half+1,y-half:y+half+1,z],dtype=np.float32).T
        tile=Image.fromarray(np.clip(np.rint((a+20)*255/180),0,255).astype(np.uint8)).resize((144,144),Image.Resampling.NEAREST).convert('RGB')
        pen=ImageDraw.Draw(tile);gap=round(s['radius_mm']/sx*144/(2*half+1))+2
        for sign in (-1,1):
            pen.line((72+sign*gap,72,72+sign*(gap+5),72),fill='#faca64')
            pen.line((72,72+sign*gap,72,72+sign*(gap+5)),fill='#faca64')
        px=155+195*j
        canvas.paste(tile,(px,dy))
        yes=bool(g[{'routine':'paired_routine','low':'raw_low'}.get(k,k)])
        text(px,dy+148,f"{float(m[k+'_ring_minus_core_hu']):.1f} HU · "+('命中' if yes else '漏检'),16,'#006b61' if yes else '#53626a')
canvas.save(out/'三处原未找回的同层CT.png')

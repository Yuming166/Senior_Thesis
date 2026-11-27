"""Prepare identity-hidden, ordering-randomized comparisons only at frozen weak candidates."""
from pathlib import Path
import hashlib,json
import numpy as np
from PIL import Image,ImageDraw,ImageFont
root=Path(__file__).resolve().parents[1]
out=root/'reviewed';pan=out/'panels';pan.mkdir(exist_ok=True)
rng=np.random.default_rng(42876)
ctl=json.loads((root/'locked/control.json').read_text())['cases']
tiles=[(alias,reg) for alias, arms in ctl.items() for reg in arms['multi_review'] if reg['action']=='weak']
rng.shuffle(tiles)
ft=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',16)
items=[]
for seq,(alias,r) in enumerate(tiles,1):
    ref=f'P{seq:02d}'
    with np.load(root/'model_input'/f'{alias}.npz') as f:
        low=f['low'][1:-1];sx,sy=f['spacing_xy'];zz=f.get('z_positions_mm',None)
    names=['multi_strong','multi_review'];rng.shuffle(names)
    datasets=[low]+[np.load(root/'render'/f'{alias}-{name}.npy',mmap_mode='r') for name in names]
    im=Image.new('RGB',(863,557),'white');draw=ImageDraw.Draw(im)
    x,y=int(round(r['x'])),int(round(r['y']))
    hx=max(22,int(np.ceil((r['radius_mm']+11)/sx)));hy=max(22,int(np.ceil((r['radius_mm']+11)/sy)))
    x0,x1=max(0,x-hx),min(512,x+hx+1);y0,y1=max(0,y-hy),min(512,y+hy+1)
    for j in range(5):
        tx=64+j*159
        text=f'{(j-2):+} section' if zz is None else f'{float(zz[j+1]-zz[3]):+.1f} mm'
        draw.text((tx+31,30),text,fill='black',font=ft)
        for k,a in enumerate(datasets):
            dy=57+k*161
            if j==0:draw.text((8,dy+63),['LD','X','Y'][k],fill='black',font=ft)
            patch=np.clip(np.rint((a[j,y0:y1,x0:x1]+20)*255/180),0,255).astype('uint8')
            thumb=Image.fromarray(patch).resize((149,149),Image.Resampling.NEAREST).convert('RGB')
            im.paste(thumb,(tx,dy))
            draw.line((tx+74,dy-2,tx+74,dy-1),fill='black',width=2)
    draw.text((15,5),f'{ref}    WL 70 / WW 180    Candidate centered in each panel.',font=ft,fill='black')
    im.save(pan/f'{ref}.png')
    items.append({'panel':ref,'alias':alias,'x':r['x'],'y':r['y'],'radius_mm':r['radius_mm'],'planes':r['planes'],'X':names[0],'Y':names[1]})
(out/'order-key.json').write_text(json.dumps(items,indent=2))
print(len(items),'comparison panels')

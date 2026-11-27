from pathlib import Path
import json
import nibabel as nib
import numpy as np
from PIL import Image,ImageDraw,ImageFont
root=Path(__file__).resolve().parent
src=root.parent/'detectors-v1/ct'
font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',15)
for alias,case,inst in [('A','L143',115),('B','L109',25)]:
    meta=json.loads((src/(case+'.json')).read_text())
    k=meta['instance'].index(inst)
    vol=nib.load(src/(case+'.nii'))
    low=np.array(vol.dataobj[:,:,k-3:k+4],dtype='float32').transpose(2,1,0)
    sx,sy,_=vol.header.get_zooms()[:3]
    assert low.shape==(7,512,512)
    np.savez_compressed(root/'input'/f'{alias}.npz',low=low,sx=sx,sy=sy,case=case,center_index=k,instance=inst,z_mm=meta['z_mm'][k])
    np.savez_compressed(root/'blind'/f'{alias}_HU.npz',low=low[1:6],spacing_xy=np.array([sx,sy]),mm=np.arange(-4,5,2))
    preview=Image.new('RGB',(3*392,2*413),'white')
    for j,offset in enumerate(range(-2,3)):
        arr=np.clip(np.round((low[j+1]+20)*255/180),0,255).astype('uint8')
        frame=Image.fromarray(arr)
        im=Image.new('RGB',(550,555),'#24292d')
        im.paste(frame,(32,30));d=ImageDraw.Draw(im)
        for tick in range(0,512,32):
            d.line((tick+32,25,tick+32,29),fill='white');d.line((26,tick+30,31,tick+30),fill='white')
            if tick%64==0:
                d.text((tick+32,7),str(tick),font=font,fill='white');d.text((1,tick+24),str(tick),font=font,fill='white')
        im.save(root/'blind'/f'{alias}_plane_{j}.png')
        im.thumbnail((386,386));xx=(j%3)*392;yy=(j//3)*413
        preview.paste(im,(xx,yy+24));pd=ImageDraw.Draw(preview);pd.text((xx+8,yy+2),f'{alias}   z = {offset*2:+} mm',fill='black',font=font)
    preview.save(root/'blind'/f'{alias}_sheet.png')

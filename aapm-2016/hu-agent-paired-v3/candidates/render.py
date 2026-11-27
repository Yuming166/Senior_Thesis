from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage as ndi

OUT=Path(__file__).resolve().parent
FONT=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',14)
BOLD=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf',17)
SIZE=153

def view(volume,point,spacing,kind,fov,offset=0):
    x,y,z=point
    # Screen-right is increased native x for axial/coronal and increased y for sagittal.
    # Screen-up is superior on MPR. Native axial screen-up is anterior.
    offsets=(np.arange(SIZE,dtype=np.float32)-(SIZE-1)/2)*fov/SIZE
    a,b=np.meshgrid(offsets,offsets)
    if kind=='axial':
        iz=z+offset
        if iz<0 or iz>=volume.shape[2]:return Image.new('RGB',(SIZE,SIZE),'black')
        v=ndi.map_coordinates(volume[:,:,iz],[x+a/spacing[0],y+b/spacing[1]],output=np.float32,order=1,mode='constant',cval=-100)
    elif kind=='coronal':
        v=ndi.map_coordinates(volume[:,y,:],[x+a/spacing[0],z-b/spacing[2]],output=np.float32,order=1,mode='constant',cval=-100)
    else:
        v=ndi.map_coordinates(volume[x,:,:],[y+a/spacing[1],z-b/spacing[2]],output=np.float32,order=1,mode='constant',cval=-100)
    im=Image.fromarray((np.clip((v+35)/190,0,1)*255).astype('uint8')).convert('RGB')
    dr=ImageDraw.Draw(im);mid=(SIZE-1)//2
    for x1,y1,x2,y2 in ((mid,0,mid,8),(mid,SIZE-9,mid,SIZE-1),(0,mid,8,mid),(SIZE-9,mid,SIZE-1,mid)):
        dr.line((x1,y1,x2,y2),fill='#39dbdf',width=2)
    pixels=round(10/fov*SIZE)
    dr.line((7,SIZE-8,7+pixels,SIZE-8), fill='black',width=4)
    dr.line((7,SIZE-8,7+pixels,SIZE-8), fill='white',width=2)
    return im

def render(rec,ct,mask):
    pat=rec['patient'];spacing=np.array(rec['spacing_mm'])
    headings=['Axial context','Axial  -2','Axial  -1','Axial  0','Axial  +1','Axial  +2','Coronal','Sagittal']
    left=154;gap=4;top=70
    for page in range(3):
        rows=rec['candidates'][page*6:page*6+6]
        im=Image.new('RGB',(left+8*(SIZE+gap)+8,top+len(rows)*(SIZE+9)+20),'#121920')
        d=ImageDraw.Draw(im)
        d.text((12,8),f'{pat}    |    Candidate review    {page+1} / 3',font=BOLD,fill='#f5f7f9')
        d.text((440,11),'Window -35 to 155 HU  |  white bar = 10 mm  |  cyan edge ticks indicate center',font=FONT,fill='#c7d4df')
        for j,s in enumerate(headings):d.text((left+j*(SIZE+gap)+3,44),s,font=BOLD,fill='#d8e3e9')
        for i,row in enumerate(rows):
            y=top+i*(SIZE+9);x0,y0,z=row['xyz'];r=row['radius_mm']
            d.text((12,y+18),row['candidate_id'],font=BOLD,fill='#edf6f9')
            d.text((12,y+47),f'x {x0}   y {y0}',font=FONT,fill='#c7d4df')
            d.text((12,y+68),f'z {z}   r {r:g} mm',font=FONT,fill='#c7d4df')
            fov=max(52,5.1*r)
            images=[view(ct,row['xyz'],spacing,'axial',185),*[view(ct,row['xyz'],spacing,'axial',fov,k) for k in (-2,-1,0,1,2)],view(ct,row['xyz'],spacing,'coronal',fov),view(ct,row['xyz'],spacing,'sagittal',fov)]
            for j,image in enumerate(images):im.paste(image,(left+j*(SIZE+gap),y))
        dest=OUT/'montages'/f'{pat}_p{page+1}.jpg'
        temp=dest.with_suffix('.partial')
        im.save(temp,format='JPEG',quality=95,subsampling=0);temp.replace(dest)

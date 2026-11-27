"""Display the fixed detector's components for the two nearby reference locations."""
from measure import refs,arms,mask_path,vol_path,combine,out
from scipy import ndimage
from PIL import Image,ImageDraw,ImageFont
import numpy as np
import nibabel as nib

case='L291';model='liver_lesions'
selected=('L291_1','L291_3')
textfont='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
canvas=Image.new('RGB',(1140,480),'white')
pen=ImageDraw.Draw(canvas)
def label(x,y,s,size,color='#25424a'):
    pen.text((x,y),s,font=ImageFont.truetype(textfont,size,index=2),fill=color)
label(20,8,'同一患者的两处转移灶：检测模型把两个候选合成了一个',28)
label(20,54,'沿头脚方向展开。灰阶为各组同一冠状面，彩色为局部薄层内对应候选的分割边缘投影。',17)
hits={(r['arm'],r['lesion']):r for r in combine('per_lesion.csv') if r['case']==case and r['model']==model and r['lesion'] in selected}
coords={lid:tuple(round(float(refs[lid][k])) for k in ('x','y','z_mm')) for lid in selected}
import json
from measure import data
zmap=np.array(json.loads((data/'detectors-v1/ct'/f'{case}.json').read_text())['z_mm'])
x0=127;x1=177;y0=272
center_z=int(np.argmin(abs(zmap-((coords[selected[0]][2]+coords[selected[1]][2])/2))))
z0=center_z-11;z1=center_z+12
sx=float(refs[selected[0]]['sx'])
sz=abs(float(zmap[1]-zmap[0]))
w=237;h=round(w*(z1-z0)*sz/((x1-x0)*sx))
h=min(h,268)
titles=('无引导','原有保护','统一新动作','智能体选择')
for idx,(a,title) in enumerate(zip(arms,titles)):
    px=30+idx*282;py=134
    label(px,91,title,20)
    img=np.asarray(nib.load(vol_path(case,a)).dataobj[x0:x1,y0,z0:z1],dtype=float)
    # Higher physical Z corresponds to larger native z and is displayed at the top.
    assert zmap[1]>zmap[0]
    gray=np.uint8(np.clip(np.rint((img.T[::-1]+20)*255/180),0,255))
    tile=Image.fromarray(gray).resize((w,h),Image.Resampling.BILINEAR).convert('RGB')
    mask=np.asarray(nib.load(mask_path(case,a,model)).dataobj)==1
    labels,_=ndimage.label(mask,np.ones((3,3,3),np.uint8))
    for lid,color in zip(selected,('#4ee3ee','#ffc04d')):
        c=hits[a,lid]['candidate']
        if not c:continue
        num=int(c.rsplit('-',1)[1])
        slab=(labels[x0:x1,y0-13:y0+14,z0:z1]==num).any(axis=1).T[::-1]
        roi=Image.fromarray(np.uint8(slab)*255).resize((w,h),Image.Resampling.NEAREST)
        mm=np.asarray(roi)>0
        edge=mm&~ndimage.binary_erosion(mm,iterations=2)
        tile.paste(color,(0,0,w,h),Image.fromarray(edge.astype('uint8')*255))
    canvas.paste(tile,(px,py)); draw=ImageDraw.Draw(canvas)
    for lid,num in zip(selected,('1','3')):
        xi,_,z=coords[lid]
        zi=int(np.argmin(abs(zmap-z)))
        point=(px+round((xi-x0+.5)*w/(x1-x0)),py+round((z1-1-zi+.5)*h/(z1-z0)))
        xx,yy=point
        draw.line((xx-3,yy,xx+3,yy),fill='white',width=1)
        draw.line((xx,yy-3,xx,yy+3),fill='white',width=1)
        label(xx+6,yy-14,num,13,'#ffffff')
    label(px,py+h+5,'两处分别命中' if all(hits[a,lid]['detected']=='1' for lid in selected) else '一个候选，仅配给第 3 灶',16)
label(20,445,'白色十字标出官方中心。青色代表匹配 L291_1 的成分，黄色代表匹配 L291_3 的成分。',17)
canvas.save(out/'两处转移灶的检测掩膜.png')

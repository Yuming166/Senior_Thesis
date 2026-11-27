"""After the gate is locked, display the blind primary hypothesis beside official reference planes."""
import csv,json
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from score import study,read
out=study/"evaluation"

blind=study/'blind'
assert (blind/'decision_lock.json').is_file()
mapping=json.loads((blind/'admin/map.json').read_text())
site=next(r for r in mapping if r['id']=='L291_3' and r['place']=='target')
report=next(r for r in read(blind/'解盲后逐位置决策.csv') if r['匿名编号']==site['anon_id'])
packet=Path(json.loads((blind/'admin/materials.json').read_text())['packet'])/site['anon_id']
pairs=read(packet/'pair_index.csv')
main=next(r for r in pairs if r['pair']=='high_nearz')
assert main['pair'] in report['低剂量过渡及层间变化']
alt=next(r for r in pairs if r['pair']=='high_zplus')
def unpack(x):return tuple(map(int,x.split(',')))
p,q=map(unpack,(main['p_relative_zyx'],main['q_relative_zyx']))
ext=unpack(alt['q_relative_zyx'])
archive=np.load(packet/'native.npz')
ct=archive['LD'];sx,sy,sz=map(float,archive['spacing_xyz_mm'])
refs={r['lesion']:r for r in read(study.parent/'blind-astra-v1/results/reference.csv')}
g3,g1=refs['L291_3'],refs['L291_1']
g3off=(0,0,0)
g1off=(int(round((float(g1['z_mm'])-float(g3['z_mm']))/sz)),int(round(float(g1['y'])-float(g3['y']))),int(round(float(g1['x'])-float(g3['x']))))
panels=[(p[0],[(p,'P','peak'),(q,'Q','peak')],'盲读主假设的两个高密度峰'),
        (g3off[0],[(g3off,'3','ref')],'官方 L291_3 中心'),
        (g1off[0],[(g1off,'1','ref'),(ext,'Q′','alt')],'官方 L291_1 中心与另一亮峰')]
white='#ffffff';teal='#0a7d79';orange='#ffb655';blue='#57dfe3';purple='#ffb1f1'
fontpath='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
def font(px):return ImageFont.truetype(fontpath,px,index=2)
canvas=Image.new('RGB',(1035,491),'white');d=ImageDraw.Draw(canvas)
def txt(x,y,s,size,col='#193d40'):d.text((x,y),s,font=font(size),fill=col)
txt(22,8,'L291：盲读的取样点与官方两处标记',28)
txt(22,52,'同一块原始低剂量 CT，同窗显示。z 为相对 L291_3 中心的物理距离。官方位置在选版锁定后叠加。',16)
n=263
for i,(z,pts,title) in enumerate(panels):
    x0=29+i*340;y0=128
    txt(x0,90,f'{z*sz:+.0f} mm  ·  {title}',16)
    img=ct[z+ct.shape[0]//2].astype('float32')
    arr=np.rint(np.clip((img-15)/120,0,1)*255).astype(np.uint8)
    im=Image.fromarray(arr).resize((n,n),Image.Resampling.NEAREST).convert('RGB');canvas.paste(im,(x0,y0))
    for (_,dy,dx),name,k in pts:
        xx=x0+(dx+ct.shape[2]//2+.5)*n/ct.shape[2]
        yy=y0+(dy+ct.shape[1]//2+.5)*n/ct.shape[1]
        col={'peak':orange,'alt':purple,'ref':blue}[k]
        if k=='ref':
            d.ellipse((xx-7,yy-7,xx+7,yy+7),outline=col,width=2)
        else:
            for v in (-1,1):
                d.line((xx+v*3,yy,xx+v*7,yy),fill=col,width=2)
                d.line((xx,yy+v*3,xx,yy+v*7),fill=col,width=2)
        txt(xx+8,yy-21,name,15,col)
txt(22,405,'橙色 P/Q 是读者主查的一对，位于同一层。青色圆为官方标记中心，粉色 Q′ 属于另一组向上跨层的亮峰。',16)
txt(22,442,'取样点与标记几何接近只说明位置关系；它是否代表同一个解剖结构，还需结合原始切片判断。',16)
canvas.save(out/'盲读种子与两处标记的原图对照.png')

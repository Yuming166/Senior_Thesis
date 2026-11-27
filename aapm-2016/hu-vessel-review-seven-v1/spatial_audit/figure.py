"""View scaled original LD and the auxiliary overlay, adding reference points only after lock."""
import argparse
import textwrap
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from common import OUT,coords,read,load,parse_tuple
from audit import packet

fontpath='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
def font(n):return ImageFont.truetype(fontpath,n,index=2)
def make(new_pairs):
    packet_dir,_,_=packet()
    archive=np.load(packet_dir/'native.npz')
    ld=archive['LD']; hard=archive['vessel_core']; edge=archive['vessel_uncertain']
    ref=coords('L291','L291_3')
    zz,yy,xx=ld.shape
    sy,sx=archive['spacing_xyz_mm'][1::-1]
    center=np.array(ld.shape)//2
    pts=[]
    for r in read(OUT/'上轮盲读种子与本轮血管覆盖.csv'):
        if r['old_primary']=='1':
            pts.append((parse_tuple(r['relative_zyx']),'旧'+r['seed'].upper(),'old'))
    colors={'old':'#ffa8f6','new':'#64ff76','ref':'#67eaff'}
    lookup={r['pair']:r for r in read(packet_dir/'pairs.csv')}
    for j,name in enumerate(new_pairs):
        v=lookup[name]
        for end in 'pq':
            label='新'+end.upper() if len(new_pairs)==1 else f'{j+1}'+end.upper()
            pts.append((parse_tuple(v[end]),label,'new'))
    if not new_pairs:
        surviving=read(OUT/'屏蔽前后极值与官方标记.csv')
        for lid in ['L291_3','L291_1']:
            r=min((r for r in surviving if r['eligible_after']=='True' and r['official']==lid),key=lambda r:float(r['d3_mm']))
            pts.append((parse_tuple(r['relative_zyx']),'余'+lid[-1],'new'))
    for lid in ['L291_3','L291_1']:
        pts.append(((coords('L291',lid)-ref)[::-1],lid[-1],'ref'))
    zs=sorted(set(p[0][0] for p in pts))
    columns=min(4,len(zs))
    rows=(len(zs)+columns-1)//columns
    dim=222
    w=max(995,columns*(dim+19)+35)
    h=128+rows*(dim*2+66)+126
    im=Image.new('RGB',(w,h),'white'); d=ImageDraw.Draw(im)
    def text(pos,t,n,col='#18363f',**kw):d.text(pos,t,font=font(n),fill=col,**kw)
    text((15,10),'低剂量 CT 上的候选种子、血管提示与双灶标记',24)
    text((15,52),'每列为同一原生轴位层。上图显示原图，下图叠加独立血管模型和取样位置。',16)
    if new_pairs:
        text((15,79),'绿十字为本轮 '+('、'.join(f'{k+1}={v}' for k,v in enumerate(new_pairs)) if len(new_pairs)>1 else new_pairs[0])+' 端点。',15)
    else:
        text((15,79),'本轮未形成双端点。绿十字「余3 / 余1」是事后距各官方中心最近的剩余极值。',15)
    for k,z in enumerate(zs):
        column=k%columns;section=k//columns
        x0=(w-(dim+19)*columns)//2+9+column*(dim+19); top=121+section*(2*dim+66)
        text((x0,top),f'相对层 {z:+d}  /  {2*z:+.0f} mm',16)
        yi=top+28
        h0=ld[z+center[0]]
        gray=np.rint(255*np.clip((h0-15)/120,0,1)).astype('uint8')
        native=Image.fromarray(gray).convert('RGB').resize((dim,dim),Image.Resampling.NEAREST)
        im.paste(native,(x0,yi))
        rgb=np.repeat(gray[:,:,None],3,axis=2).astype(float)
        for mask,col in ((edge[z+center[0]],(252,177,57)),(hard[z+center[0]],(239,46,55))):
            rgb[mask]=.52*rgb[mask]+.48*np.array(col)
        over=Image.fromarray(rgb.astype('uint8')).resize((dim,dim),Image.Resampling.NEAREST)
        yo=yi+dim+5
        im.paste(over,(x0,yo))
        by_place={}
        for p,label,style in pts:
            if p[0]==z:by_place.setdefault(tuple(p[1:]),[]).append((label,style))
        for ((dy,dx),labels) in by_place.items():
            px=x0+int((center[2]+dx+.5)*dim/xx)
            py=yo+int((center[1]+dy+.5)*dim/yy)
            for j,(label,style) in enumerate(labels):
                c=colors[style]
                if style=='old':
                    d.rectangle((px-6,py-6,px+6,py+6),outline=c,width=2)
                elif style=='new':
                    d.line((px-8,py,px+8,py),c,2);d.line((px,py-8,px,py+8),c,2)
                else:
                    d.ellipse((px-7,py-7,px+7,py+7),outline=c,width=2)
                labely=py-23+22*j
                labelx=max(x0+2,px-34) if style=='new' else min(x0+dim-43,px+7)
                text((labelx,labely),label,15,c,stroke_width=1,stroke_fill='black')
        # 10 mm in each native transverse slice
        xbar=x0+9; ybar=yi+dim-15; length=round(10*dim/(xx*sx))
        d.line((xbar,ybar,xbar+length,ybar),'white',3)
        text((xbar,ybar-16),'10 mm',11,'white',stroke_width=1,stroke_fill='black')
    y=121+rows*(2*dim+66)
    text((15,y),'红色为辅助模型核心，橙色为不确定带。粉方块为上一轮主查的两个亮峰。',16)
    text((15,y+29),'青圈 3 / 1 为选版锁定后叠加的 L291_3 / L291_1 官方中心。血管提示未经人工血管标注核验。',15)
    text((15,y+58),'各图共享同一视野和 15–135 HU 显示窗。上排保留原始 CT 灰度。',15)
    im.save(OUT/'L291双灶原图血管覆盖与新旧种子.png')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('pairs',nargs='*')
    make(p.parse_args().pairs)

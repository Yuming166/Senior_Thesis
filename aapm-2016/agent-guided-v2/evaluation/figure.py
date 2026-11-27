"""Show the same window at each gold key-plane center; order all, no post hoc case picking."""
from pathlib import Path
import csv
import numpy as np
from PIL import Image,ImageDraw,ImageFont
P=Path(__file__).resolve().parents[1]
def load(path):
    with path.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def font(sz):
    return ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',sz,index=2)
def make():
    scores=load(P/'evaluation/肝内背景敏感性分析.csv')
    marks=[r for r in load(P/'admin/labels.csv') if r['status']=='verified_center' and float(r['z_offset_mm'])==0.]
    marks.sort(key=lambda r:(r['alias'],r['lesion']))
    w,h=1020,151+(len(marks)*178)+60
    pic=Image.new('RGB',(w,h),'white');pen=ImageDraw.Draw(pic)
    pen.text((25,12),'独立测试病例 · 同一处标注的四种生成结果',font=font(28),fill='#183b40')
    pen.text((25,62),'窗位 70、窗宽 180。图下为肝内环带均值减中心均值（揭盲后复核）。负值表示中心更亮。',font=font(16),fill='#455a60')
    arms=['raw','baseline','single','multi_strong','multi_review']
    labels=['原始低剂量','无引导','单智能体','会诊强保护','会诊强＋弱备选']
    for j,title in enumerate(labels):
        pen.text((143+j*173,110),title,font=font(18),fill='#294349')
    for i,r in enumerate(marks):
        alias=r['alias'];dy=148+i*178;rid=r['lesion']
        pen.text((12,dy+48),alias,font=font(20),fill='#294349')
        pen.text((12,dy+79),rid,font=font(13),fill='#44575d')
        x=int(round(float(r['x'])));y=int(round(float(r['y'])));radius=float(r['radius'])
        size=max(24,min(56,int(np.ceil(radius*2.8))))
        for j,arm in enumerate(arms):
            if arm=='raw':
                with np.load(P/'model_input'/f'{alias}.npz') as f:im=f['low'][3]
            else:im=np.load(P/'render'/f'{alias}-{arm}.npy',mmap_mode='r')[2]
            patch=np.pad(im,size,mode='edge')[y:y+2*size+1,x:x+2*size+1]
            disp=Image.fromarray(np.clip(np.rint((patch+20)*255/180),0,255).astype('uint8')).resize((132,132),Image.Resampling.NEAREST).convert('RGB')
            a=ImageDraw.Draw(disp);gap=np.clip(int(radius*132/(2*size+1))+2,8,44)
            for d in (-1,1):
                a.line((66+d*gap,66,66+d*(gap+6),66),fill='#f3c756',width=1)
                a.line((66,66+d*gap,66,66+d*(gap+6)),fill='#f3c756',width=1)
            px=143+173*j;pic.paste(disp,(px,dy))
            rec=next(t for t in scores if t['alias']==alias and t['arm']==arm and t['lesion']==rid)
            pen.text((px+24,dy+133),f"{float(rec['liver_ring_minus_fixed_core_HU']):.1f} HU",font=font(16),fill='#24454b')
    pen.text((25,h-45),'黄色短线标出官方定位。三个位置在原始低剂量上都已被独立检测器检出。',font=font(16),fill='#526167')
    pic.save(P/'evaluation/真实标注同位置对照.png')
if __name__=='__main__':make()

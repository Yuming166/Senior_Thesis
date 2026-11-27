"""Display the two additional detected findings on their original reference key-slice LDCT."""
import json,sys,zipfile
from PIL import Image,ImageDraw,ImageFont
from lock import R
from score import rows
sys.path.insert(0,str(R.parent/'tools'))
from prepare import members,dicom,as_display
def main():
    result=R/'results'; picks=json.loads((result/'comparison.json').read_text())['astra_only']
    if not picks:return
    gt={g['lesion']:g for g in rows(result/'findings.csv')}
    pred={p['candidate']:p for p in rows(result/'predictions_scored.csv')}
    im=Image.new('RGB',(856,115+245*len(picks)),'#14181c')
    draw=ImageDraw.Draw(im)
    font=lambda s:ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',s)
    draw.text((18,9),'Astra 新命中的肝转移灶',font=font(26),fill='white')
    for x,t in [(16,'官方关键层 · 低剂量原图'),(315,'同处放大'),(590,'定位核对')]:draw.text((x,58),t,font=font(18),fill='#e5e9ec')
    with zipfile.ZipFile(R.parent/'archives/train-quarter.zip') as z:
        for j,k in enumerate(picks):
            g=gt[k]; p=pred[g['candidate']]
            assert p['z']==g['z']
            a=as_display(dicom(z,members(z,g['case'])[int(g['instance'])]))
            x=int(g['x']);y=int(g['y']);radius=float(g['radius']);top=89+245*j
            im.paste(a.resize((210,210)),(20,top));s=210/512
            draw.rectangle((20+(x-32)*s,top+(y-32)*s,20+(x+32)*s,top+(y+32)*s),outline='#e9c35c',width=1)
            tile=a.crop((x-32,y-32,x+32,y+32)).resize((210,210),Image.Resampling.NEAREST)
            im.paste(tile,(315,top));im.paste(tile,(590,top))
            factor=210/64;cx=590+32.5*factor;cy=top+32.5*factor;rr=radius*factor
            draw.ellipse((cx-rr,cy-rr,cx+rr,cy+rr),outline='#e9c35c',width=2)
            px=cx+(int(p['x'])-x)*factor;py=cy+(int(p['y'])-y)*factor
            draw.line((px-5,py,px+5,py),fill='#63ece6',width=2);draw.line((px,py-5,px,py+5),fill='#63ece6',width=2)
            draw.text((20,top+210),k,font=font(17),fill='white')
            draw.text((590,top+209),'中心距离 '+g['xy_error_mm']+' mm',font=font(16),fill='white')
    draw.text((18,im.height-27),'黄圈为官方标注，青色十字为锁定的 Astra 候选中心。所有标记均在盲读后添加。',font=font(15),fill='#d2d9db')
    im.save(result/'additional-detections.png')
if __name__=='__main__':main()

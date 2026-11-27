"""Make a post-unblinding map of misses on the original low-dose key slices."""
import csv,io,math,sys,zipfile
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from lock import R
sys.path.insert(0,str(R.parent/'tools'))
from prepare import members,dicom,as_display
def main():
    res=R/'results'
    with (res/'findings.csv').open() as f:rows=[r for r in csv.DictReader(f) if r['detected']=='0']
    if not rows:return
    rows.sort(key=lambda r:(r['case'],int(r['lesion'].split('_')[-1])))
    labels={'Cancer (metastasis)':'转移灶','Hemangioma':'血管瘤','Benign cyst':'囊肿','Post op/Post RFA defect':'术后或消融改变','Vascular - Perfusion defect':'灌注改变','Focal fat/focal fatty sparing':'局灶脂肪改变'}
    font=lambda sz:ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',sz)
    cols=5;w=196;h=190
    im=Image.new('RGB',(cols*w,76+math.ceil(len(rows)/cols)*h),'#15191e');d=ImageDraw.Draw(im)
    d.text((12,5),'盲读未命中的官方标注',font=font(25),fill='white')
    d.text((12,43),'仅在评分后加上黄色定位圈。图像为四分之一剂量，显示窗宽 180、窗位 70。',font=font(16),fill='#d0d8df')
    with zipfile.ZipFile(R.parent/'archives/train-quarter.zip') as q:
        cache={}
        for i,r in enumerate(rows):
            case=r['case'];x,y=int(r['x']),int(r['y']);rad=float(r['radius'])
            if case not in cache:cache[case]=members(q,case)
            a=as_display(dicom(q,cache[case][int(r['instance'])]));extent=max(29,int(np.ceil(rad*1.9)))
            patch=a.crop((x-extent,y-extent,x+extent+1,y+extent+1)).resize((146,146),Image.Resampling.NEAREST)
            xp=i%cols*w+12;yp=i//cols*h+75
            im.paste(patch,(xp,yp))
            rr=rad*146/(2*extent+1);cx=xp+73;cy=yp+73
            d.ellipse((cx-rr,cy-rr,cx+rr,cy+rr),outline='#ffc659',width=1)
            d.text((xp,yp+147),r['lesion']+' '+labels.get(r['diagnosis'],r['diagnosis']),font=font(14),fill='white')
    im.save(res/'misses.png')
if __name__=='__main__':main()

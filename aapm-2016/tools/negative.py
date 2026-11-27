"""Count dark-template peaks in a preselected liver parenchymal patch of a negative case."""
import csv
import io
import zipfile
from xml.etree import ElementTree as ET

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.signal import fftconvolve
from scipy.ndimage import gaussian_filter
from prepare import ARCH, OUT, members, dicom, as_display
from evaluate import pixels, masks
FOLDER=OUT/'L109'
# Selected within right hepatic parenchyma on the reference before reviewing the edited image.
CX,CY,RX,RY=132,222,48,57
RADIUS=7
THRESHOLD=20
GAP=14

def verify_normal():
    with zipfile.ZipFile(ARCH/'train-labels.zip') as z:
        workbook=next(n for n in z.namelist() if n.endswith('.xlsx'))
        with zipfile.ZipFile(io.BytesIO(z.read(workbook))) as wb:
            ns={'s':'http://schemas.openxmlformats.org/spreadsheetml/2006/main'}
            strings=[''.join(x.itertext()) for x in ET.fromstring(wb.read('xl/sharedStrings.xml'))]
            rows=ET.fromstring(wb.read('xl/worksheets/sheet1.xml')).findall('.//s:row',ns)
            found=False
            for row in rows:
                vs=[strings[int(c.find('s:v',ns).text)] for c in row.findall('s:c',ns) if c.get('t')=='s' and c.find('s:v',ns) is not None]
                if 'L109' in vs and 'Normal' in vs:found=True
            assert found,'L109 must be a confirmed negative case'
    with zipfile.ZipFile(ARCH/'train-full.zip') as full, zipfile.ZipFile(ARCH/'train-quarter.zip') as low:
        fd=dicom(full,members(full,'L109')[25]);qd=dicom(low,members(low,'L109')[25])
        for tag in ('Rows','Columns','PixelSpacing','ImagePositionPatient','ImageOrientationPatient','SliceThickness','ConvolutionKernel'):
            assert getattr(fd,tag)==getattr(qd,tag)
        for d,name in ((fd,'reference'),(qd,'input')):
            original=as_display(d)
            if (FOLDER/(name+'.png')).exists():
                assert np.array_equal(np.asarray(original),pixels(FOLDER/(name+'.png')))
            else:original.save(FOLDER/(name+'.png'))

def main():
    verify_normal()
    images={m:pixels(FOLDER/(m+'.png')) for m in ('input','gpt','reference')}
    images['gaussian']=np.rint(gaussian_filter(images['input'],0.8))
    yy,xx=np.ogrid[:512,:512]
    field=((xx-CX)/RX)**2+((yy-CY)/RY)**2<=1
    core,ring=masks(RADIUS)
    kernel=ring/ring.sum()-core/core.sum()
    fig=Image.new('RGB',(1000,300),'#151a20');draw=ImageDraw.Draw(fig)
    font=ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',17)
    rows=[]
    for col,(method,label) in enumerate((('input','低剂量'),('gaussian','高斯基线'),('gpt','GPT'),('reference','常规剂量'))):
        im=images[method]
        score=fftconvolve(im,kernel,mode='same')
        score[~field]=-np.inf
        peak=score.max()
        markers=[]
        while score.max()>=THRESHOLD:
            y,x=np.unravel_index(np.argmax(score),score.shape)
            markers.append((int(x),int(y)))
            score[(xx-x)**2+(yy-y)**2<=GAP**2]=-np.inf
        rows.append(dict(method=method,case='L109',instance=25,max_response=round(peak,3),threshold=THRESHOLD,
                         candidates=len(markers),xy=' '.join(f'{x},{y}' for x,y in markers)))
        xoff=col*250;crop=(62,148,202,296)
        tile=Image.fromarray(im.astype('uint8')).crop(crop).resize((210,222),Image.Resampling.NEAREST)
        fig.paste(tile,(xoff+15,45))
        to_x=lambda x:xoff+15+(x-crop[0])*1.5
        to_y=lambda y:45+(y-crop[1])*1.5
        draw.ellipse((to_x(CX-RX),to_y(CY-RY),to_x(CX+RX),to_y(CY+RY)),outline='#ffe08a',width=1)
        for x,y in markers:draw.ellipse((to_x(x)-4,to_y(y)-4,to_x(x)+4,to_y(y)+4),outline='#62e5ff',width=2)
        draw.text((xoff+15,9),f'{label} · {len(markers)} 个候选',font=font,fill='white')
    draw.text((15,270),'L109 阴性对照。黄圈内搜索低灰度圆形信号，蓝标为过阈候选。',font=font,fill='white')
    fig.save(FOLDER/'control.png')
    with (FOLDER/'control.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    for row in rows:print(row)
if __name__=='__main__':main()

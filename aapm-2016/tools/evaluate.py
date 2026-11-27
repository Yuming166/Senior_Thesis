"""Fixed-coordinate grading and a local template observer for the three-slice AAPM pilot."""
import csv
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import gaussian_filter
from scipy.signal import fftconvolve

from prepare import OUT
METHODS = {'input':'低剂量', 'gaussian':'高斯基线', 'gpt':'GPT 首轮', 'gpt-retry':'GPT 反馈重试', 'reference':'常规剂量'}
def pixels(path):
    with Image.open(path) as img:
        if img.width != img.height:raise ValueError('Non-square generated image')
        return np.asarray(img.convert('L').resize((512,512),Image.Resampling.LANCZOS),dtype=float)

def masks(radius):
    core=max(2,round(0.55*radius))
    inner=int(np.ceil(1.30*radius))
    outer=round(2.05*radius)
    y,x=np.ogrid[-outer:outer+1,-outer:outer+1]
    rr=x*x+y*y
    return rr<=core*core, (rr>=inner*inner)&(rr<=outer*outer)

def measure(image,x,y,core,ring):
    k=core.shape[0]//2
    patch=image[y-k:y+k+1,x-k:x+k+1]
    contrast=patch[ring].mean()-patch[core].mean()
    return contrast,patch[ring].std()

def localize(image,x,y,r,core,ring,sign):
    # A coarse cell on a fixed 32-pixel grid is disclosed to this simple observer.
    # It receives the approximate target scale and attenuation polarity, never the exact center.
    anchor_x=32*round(x/32);anchor_y=32*round(y/32)
    size=32
    kernel=ring/ring.sum()-core/core.sum()
    score=sign*fftconvolve(image,kernel,mode='same')
    search=score[anchor_y-size:anchor_y+size+1,anchor_x-size:anchor_x+size+1]
    sy,sx=np.unravel_index(np.argmax(search),search.shape)
    dist=float(np.hypot(anchor_x-size+sx-x,anchor_y-size+sy-y))
    return dist, int(dist<=r)

def surrounding_shift(input_img,candidate,x,y,r):
    # Use neighboring structures outside the marked circle to estimate local integer translation.
    yy,xx=np.mgrid[-31:32,-31:32]
    mask=xx**2+yy**2>max(10,1.3*r)**2
    yy,xx=yy[mask]+y,xx[mask]+x
    base=gaussian_filter(input_img,1.25)[yy,xx]
    test=gaussian_filter(candidate,1.25)
    base=base-base.mean()
    best=(-2,0,0)
    for dy in range(-5,6):
        for dx in range(-5,6):
            v=test[yy+dy,xx+dx];v=v-v.mean()
            denom=np.linalg.norm(base)*np.linalg.norm(v)
            corr=np.dot(base,v)/denom if denom else -2
            if corr>best[0]:best=(corr,dx,dy)
    return best

def patch_ssim(a,b):
    # Wang et al. Gaussian weights, 11x11, population covariances, 8-bit data range.
    def avg(v):return gaussian_filter(v,1.5,truncate=3.5)
    ma,mb=avg(a),avg(b)
    va,vb=avg(a*a)-ma*ma,avg(b*b)-mb*mb
    cov=avg(a*b)-ma*mb
    c1,c2=(0.01*255)**2,(0.03*255)**2
    field=(2*ma*mb+c1)*(2*cov+c2)/((ma*ma+mb*mb+c1)*(va+vb+c2))
    return field[5:-5,5:-5].mean()

def grade(ratio):
    if not np.isfinite(ratio):return 'weak_reference'
    if ratio<0:return 'reversal'
    if ratio<0.8:return 'attenuated'
    if ratio>1.2:return 'amplified'
    return 'within_band'

def overview(records,images):
    fontfile='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
    font=lambda n:ImageFont.truetype(fontfile,n)
    colwidth=195; header=92; height=167
    fig=Image.new('RGB',(158+colwidth*5,header+height*len(records)+39),'#151a20')
    d=ImageDraw.Draw(fig)
    d.text((12,3),'AAPM 2016  |  肝病灶局部对照',font=font(24),fill='white')
    d.text((13,43),'十字短线指向官方标注中心。每行显示同一处 64 × 64 像素区域。',font=font(14),fill='#cbd5de')
    for i,method in enumerate(METHODS):d.text((164+i*colwidth,66),METHODS[method],font=font(16),fill='white')
    for j,row in enumerate(records):
        case=row['case'];x=int(row['x']);y=int(row['y']);top=header+j*height
        d.text((12,top+30),row['lesion'],font=font(21),fill='white')
        d.text((12,top+65),'肝转移灶' if 'metastasis' in row['dx'] else '良性囊肿',font=font(16),fill='#d7dbdf')
        for i,method in enumerate(METHODS):
            left=162+i*colwidth
            if method not in images[case]:
                d.text((left+44,top+52),'未重试',font=font(15),fill='#a7afb5');continue
            pix=images[case][method][y-32:y+32,x-32:x+32]
            tile=Image.fromarray(np.rint(np.clip(pix,0,255)).astype('uint8')).resize((150,150),Image.Resampling.NEAREST)
            fig.paste(tile,(left,top))
            cx=left+76;cy=top+76;delta=max(16,int(float(row['radius'])*150/64)+3)
            for s in [-1,1]:
                d.line((cx+s*delta,cy,cx+s*(delta+6),cy),fill='#ffd86b',width=2)
                d.line((cx,cy+s*delta,cx,cy+s*(delta+6)),fill='#ffd86b',width=2)
    d.text((12,fig.height-32),'输入和参考使用同一窗宽 180、窗位 70。生成图按整幅缩回 512 × 512；数据显示为 8 位灰度。',font=font(14),fill='#cbd5de')
    fig.save(OUT/'comparison.png')

def main():
    records=list(csv.DictReader((OUT/'selected.csv').open()))
    images={}
    output=[]
    for row in records:
        case=row['case'];fold=OUT/case
        if case not in images:
            ims={m:pixels(fold/(m+'.png')) for m in METHODS if (fold/(m+'.png')).exists()}
            if not {'input','reference','gpt'}.issubset(ims):raise ValueError('Missing input/reference/edit for '+case)
            ims['gaussian']=np.rint(gaussian_filter(ims['input'],0.8))
            images[case]=ims
        ims=images[case];x=int(row['x']);y=int(row['y']);r=float(row['radius']);core,ring=masks(r)
        ref_c,_=measure(ims['reference'],x,y,core,ring)
        adjacent=[measure(ims['reference'],x+dx,y+dy,core,ring)[0] for dx in (-1,0,1) for dy in (-1,0,1)]
        stable=all(v*np.sign(ref_c)>=5 for v in adjacent)
        for method in METHODS:
            if method not in ims:continue
            img=ims[method];contrast,sd=measure(img,x,y,core,ring)
            ratio=contrast/ref_c if abs(ref_c)>=5 else np.nan
            offsets=[]
            for dx in (-1,0,1):
                for dy in (-1,0,1):
                    q,_=measure(img,x+dx,y+dy,core,ring);qr,_=measure(ims['reference'],x+dx,y+dy,core,ring)
                    if abs(qr)>=5:offsets.append(q/qr)
            dist,hit=localize(img,x,y,r,core,ring,np.sign(ref_c))
            region=np.s_[y-32:y+32,x-32:x+32]
            ssim=patch_ssim(img[region],ims['reference'][region])
            nc,dx,dy=surrounding_shift(ims['input'],img,x,y,r)
            shifted,_=measure(img,x+dx,y+dy,core,ring)
            output.append(dict(lesion=row['lesion'],diagnosis=row['dx'],method=method,contrast=round(contrast,3),ring_sd=round(sd,3),
                cnr=round(abs(contrast)/sd,3) if sd else '',retention=round(ratio,4),grade=grade(ratio) if stable else 'unstable_reference',reference_stable=int(stable),
                shift1_min=round(min(offsets),4) if offsets else '',shift1_max=round(max(offsets),4) if offsets else '',
                local_dist_px=round(dist,2),local_hit=hit,roi_ssim=round(ssim,4),estimated_dx=dx,estimated_dy=dy,surrounding_ncc=round(nc,4),shifted_ratio=round(shifted/ref_c,4) if stable else ""))
    with (OUT/'metrics.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=output[0]);w.writeheader();w.writerows(output)
    overview(records,images)
    for line in output:
        if line['method'] in ('input','gaussian','gpt','gpt-retry'):print(line['lesion'],line['method'],line['retention'],line['cnr'],line['local_hit'])
if __name__=='__main__':main()

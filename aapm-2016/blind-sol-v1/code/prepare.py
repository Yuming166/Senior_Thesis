"""Construct uniform, blinded slice stacks using only quarter-dose image data."""
from pathlib import Path
import hashlib,io,json,random,re,secrets,zipfile
from collections import defaultdict
import numpy as np
from PIL import Image,ImageDraw,ImageFont
import pydicom
ROOT=Path(__file__).resolve().parents[1]
reader=ROOT/'reader'; admin=ROOT/'admin'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    with zipfile.ZipFile(ROOT.parent/'archives/train-quarter.zip') as z:
        groups=defaultdict(list)
        for name in z.namelist():
            if name.endswith('.IMA'):
                groups[re.search(r'/(L\d{3})/',name)[1]].append(name)
        cases=sorted(groups)
        rng=random.Random(927014);rng.shuffle(cases)
        plan=[];mapping={}
        for n,case in enumerate(cases,1):
            alias=f'S{n:02d}';path=reader/alias;path.mkdir(exist_ok=True)
            entries=[]
            for name in groups[case]:
                buf=z.read(name);d=pydicom.dcmread(io.BytesIO(buf),stop_before_pixels=True)
                normal=np.cross(d.ImageOrientationPatient[:3],d.ImageOrientationPatient[3:])
                entries.append((float(np.dot(normal,d.ImagePositionPatient)),name,int(d.InstanceNumber),float(d.PixelSpacing[0]),float(d.PixelSpacing[1])))
            entries.sort(reverse=True)
            mapping[alias]={'case':case,'slices':[[e[2],e[0],e[3],e[4]] for e in entries]}
            font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',17)
            small=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',13)
            for start in range(1,len(entries)+1,34):
                stop=min(start+33,len(entries)); ids=list(range(max(1,start-1),min(len(entries),stop+1)+1))
                packet=f'{alias}_{start:03}_{stop:03}';images=[]
                for sheet,off in enumerate(range(0,len(ids),9),1):
                    tile_ids=ids[off:off+9]
                    w,h=550,543
                    out=Image.new('L',(3*w,((len(tile_ids)+2)//3)*h),28); draw=ImageDraw.Draw(out)
                    for slot,i in enumerate(tile_ids):
                        ds=pydicom.dcmread(io.BytesIO(z.read(entries[i-1][1])))
                        hu=ds.pixel_array.astype('float32')*float(ds.RescaleSlope)+float(ds.RescaleIntercept)
                        im=Image.fromarray(np.rint(np.clip((hu+20)/180,0,1)*255).astype('uint8'))
                        y,x=divmod(slot,3);ox=x*w+30;oy=y*h+25
                        out.paste(im,(ox,oy))
                        draw.text((ox+8,oy-23),f'Z {i:03}',font=font,fill=255)
                        for v in (128,256,384):
                            draw.text((ox+v-10,oy-17),str(v),font=small,fill=207);draw.line((ox+v,oy-4,ox+v,oy-1),fill=224)
                            draw.text((ox-28,oy+v-8),str(v),font=small,fill=207);draw.line((ox-4,oy+v,ox-1,oy+v),fill=224)
                    f=path/f'{packet}_{sheet}.jpg';out.save(f,quality=92,subsampling=0)
                    images.append({'file':str(f.relative_to(reader)),'sha256':sha(f)})
                plan.append(dict(id=packet,alias=alias,start=start,stop=stop,images=images))
            print(alias,len(entries),flush=True)
            (admin/'plan.partial.json').write_text(json.dumps(plan))
        (admin/'mapping.json').write_text(json.dumps(mapping))
        (admin/'plan.json').write_text(json.dumps(plan,indent=1))
        assert sum(len(v['slices']) for v in mapping.values())==2378
if __name__=='__main__':main()

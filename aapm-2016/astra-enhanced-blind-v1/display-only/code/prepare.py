"""Render the complete, registered research display in anonymous native-coordinate panels."""
from pathlib import Path
from hashlib import sha256
from secrets import SystemRandom
import json
import importlib.util
import nibabel as nib
import numpy as np
from PIL import Image,ImageDraw,ImageFont
R=Path(__file__).resolve().parents[1]
BASE=R.parent.parent
V2=BASE/'astra-gptimage-contrast-v2'
V3=BASE/'astra-gptimage-feedback-v3'
M=json.loads((V2/'inputs/manifest.json').read_text())
spec=importlib.util.spec_from_file_location('evaluator',V2/'reconstruction/process.py')
ev=importlib.util.module_from_spec(spec)
spec.loader.exec_module(ev)
engine=ev.engine()
units=['raw','routine','quant1','quant2','fb1','fb2','repeat1','repeat2']
rng=SystemRandom()
rng.shuffle(units)
def sha(p):
    return sha256(p.read_bytes()).hexdigest()
def save(path,v):
    path.write_text(json.dumps(v,indent=2)+'\n')
def main():
    if (R/'admin/manifest.json').exists():
        raise SystemExit('Input plan already exists.')
    font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',17)
    small=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',13)
    fd=nib.load(BASE/'detectors-full-v1/ct/L143.nii')
    ld=nib.load(M['source_nifti'])
    assert np.array_equal(fd.affine,ld.affine)
    manifest={};plan=[]
    for n,name in enumerate(units,1):
        rid=f'Q{n:02d}'
        base=V2 if name.startswith('quant') else V3
        if name=='raw':
            source=Path(M['image'])
        elif name=='routine':
            source=BASE/'detectors-full-v1/ct/L143.nii'
        else:
            source=base/'outputs'/f'{name}.png'
            qc=json.loads((base/'reconstruction'/name/'qc.json').read_text())
            assert qc['arm_pass'] and sha(source)==qc['edit_sha256']
        if name!='routine':
            with Image.open(source) as handle:
                im=handle.convert('RGB')
            w,h=im.size
        out=Image.new('L',(1100,1086),28)
        draw=ImageDraw.Draw(out)
        pixels=[]
        for i,t in enumerate(M['panels']):
            if name=='routine':
                img=np.asarray(fd.dataobj[:,:,t['z_index']]).T
                arr=np.rint(np.clip((img.astype(float)+20)/180,0,1)*255).astype(np.uint8)
            else:
                box=tuple(round(px*(w if j%2==0 else h)/1024) for j,px in enumerate(t['bbox_xyxy']))
                arr=np.asarray(im.crop(box).resize((512,512),Image.Resampling.LANCZOS).convert('L'))
                if name!='raw':
                    rec=qc['panels'][i]
                    arr=engine.shift_moving(arr,rec['moving_sample_dy_px'],rec['moving_sample_dx_px'])
                else:
                    img=np.asarray(ld.dataobj[:,:,t['z_index']]).T
                    assert np.array_equal(arr,np.rint(np.clip((img.astype(float)+20)/180,0,1)*255).astype(np.uint8))
            pixels.append(sha256(arr.tobytes()).hexdigest())
            y,x=divmod(i,2);ox=x*550+30;oy=y*543+25
            out.paste(Image.fromarray(arr),(ox,oy))
            draw.text((ox+8,oy-23),f"Z {t['reader_z']:03}",font=font,fill=255)
            for v in (128,256,384):
                draw.text((ox+v-10,oy-17),str(v),font=small,fill=207)
                draw.line((ox+v,oy-4,ox+v,oy-1),fill=224)
                draw.text((ox-28,oy+v-8),str(v),font=small,fill=207)
                draw.line((ox-4,oy+v,ox-1,oy+v),fill=224)
        p=R/'reader'/f'{rid}.png'
        out.save(p)
        plan.append(dict(id=rid,alias=rid,start=128,stop=131,images=[dict(file=p.name,sha256=sha(p))]))
        manifest[rid]=dict(arm=name,source=str(source),source_sha256=sha(source),tile_sha256=pixels)
    save(R/'admin/plan.json',plan)
    save(R/'admin/manifest.json',manifest)
if __name__=='__main__':main()

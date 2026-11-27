import csv
import hashlib
import json
import os
from pathlib import Path
import secrets
import shutil
import tempfile

import nibabel as nib
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import binary_erosion

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1]
ADMIN = HERE / 'admin'
OFFSETS = np.arange(-2, 3)
FONTPATH = '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'

def dump(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + '\n')

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda: f.read(1024*1024), b''):
            h.update(b)
    return h.hexdigest()

def organ_stats(raw,mask,sx,sy):
    hh,ww = raw.shape[1:]
    iy,ix = np.indices((hh,ww))
    radius=np.hypot((ix-ww//2)*sx,(iy-hh//2)*sy)
    rows=[]
    for ofs,hu,liver in zip(OFFSETS,raw,mask):
        report={'offset':int(ofs)}
        for nm,roi in [('core3',radius<=3),('core6',radius<=6),('ring',(radius>=14)&(radius<=21))]:
            vals=hu[liver&roi].astype(float)
            report[nm+'_n']=len(vals)
            report[nm+'_liver_fraction']=round(float((roi&liver).sum()/roi.sum()),3)
            for stat,stat_fn in [('median',np.median),('mad',lambda v:np.median(abs(v-np.median(v))))]:
                report[nm+'_'+stat+'_hu']=float(stat_fn(vals)) if len(vals) else None
        for c in [3,6]:
            v,r=report[f'core{c}_median_hu'],report['ring_median_hu']
            report[f'd{c}_hu']=round(v-r,2) if r is not None and v is not None else None
        rows.append(report)
    return rows

def panel(path, raw,mask,spacing):
    sx,sy,sz=spacing
    w,margin=204,10
    out=Image.new('RGB',(5*(w+margin)+margin,786),(25,31,35)); draw=ImageDraw.Draw(out)
    ft=ImageFont.truetype(FONTPATH,16)
    def render(im,width):
        return Image.fromarray(np.uint8(np.clip((im.astype(float)-75)/width+.5,0,1)*255)).convert('RGB')
    for k in range(5):
        x=margin+k*(w+margin)
        draw.text((x,5),f'z {k-2:+d}',font=ft,fill='white')
        for row,win in enumerate([160,90,160]):
            im=render(raw[k],win)
            if row==2:
                a=np.array(im)
                m=mask[k]; border=m&~binary_erosion(m,border_value=1)
                a[border]=[29,220,206]; im=Image.fromarray(a)
            im=im.resize((w,w),Image.Resampling.NEAREST)
            y=29+row*(w+12)
            d=ImageDraw.Draw(im);c=w//2
            for line in [(c,0,c,5),(c,w-6,c,w-1),(0,c,5,c),(w-6,c,w-1,c)]:
                d.line(line,fill=(100,220,236),width=1)
            out.paste(im,(x,y))
    for k,(section,fov,label) in enumerate(((raw[:,raw.shape[1]//2,:],raw.shape[2]*sx,'x-z through center'),(raw[:,:,raw.shape[2]//2],raw.shape[1]*sy,'y-z through center'))):
        width=370;height=round(width*5*sz/fov);x=margin+k*430
        draw.text((x,676),label+'     z -2 to +2 downward',font=ft,fill='white')
        out.paste(render(section,160).resize((width,height),Image.Resampling.NEAREST),(x,701))
    out.save(path)

def main():
    os.umask(0o077)
    assert not (ADMIN/'map.json').exists()
    assert sha(HERE/'reader_rules.txt')==(ADMIN/'rules.sha256').read_text().split()[0]
    d=Path(tempfile.mkdtemp(prefix='ct_blind_'))
    src=DATA/'hu-oracle-seven-v1/sites/sites.json'
    cases=json.loads(src.read_text())['cases']
    rows=[]
    provenance={}
    for case,sites in cases.items():
        lp=DATA/'detectors-v1/ct'/f'{case}.nii'
        mp=DATA/'feedback-study-v2/whole/organ'/f'{case}.nii.gz'
        l,m=[nib.load(p) for p in (lp,mp)]
        assert l.shape==m.shape and np.allclose(l.affine,m.affine,atol=.001)
        provenance[case]={str(p.relative_to(DATA)):sha(p) for p in (lp,mp)}
        ma=np.asarray(m.dataobj,dtype=bool)
        sx,sy,sz=[float(i) for i in l.header.get_zooms()[:3]]
        hw,hh=round(30/sx),round(30/sy)
        for s in sites:
            for place,prefix in [('target',''),('sham','sham_')]:
                sid=secrets.token_hex(4).upper()
                folder=d/sid
                folder.mkdir()
                x,y,z=int(s[prefix+'x']),int(s[prefix+'y']),s['z']
                assert min(x-hw,y-hh,z-2)>=0 and x+hw<l.shape[0] and y+hh<l.shape[1] and z+2<l.shape[2]
                sl=np.s_[x-hw:x+hw+1,y-hh:y+hh+1,z-2:z+3]
                raw=np.array(l.dataobj[sl]).T
                mask=ma[sl].T
                assert raw.shape==mask.shape==(5,2*hh+1,2*hw+1)
                np.savez_compressed(folder/'native.npz',hu_zyx=raw,liver_zyx=mask,spacing_xyz_mm=np.asarray([sx,sy,sz]),offsets=OFFSETS)
                summary=organ_stats(raw,mask,sx,sy)
                with (folder/'measurements.csv').open('w',newline='') as f:
                    writer=csv.DictWriter(f,fieldnames=list(summary[0]))
                    writer.writeheader();writer.writerows(summary)
                panel(folder/'panel.png',raw,mask,(sx,sy,sz))
                rows.append(dict(anon_id=sid,case=case,id=s['id'],place=place,x=x,y=y,z=z,radius_mm=s['radius_mm']))
    assert len(rows)==14
    secrets.SystemRandom().shuffle(rows)
    ids=[row['anon_id'] for row in rows]
    # Republish only after randomization, so directory iteration/stat order carries no source ordering.
    final=Path(tempfile.mkdtemp(prefix='ct_blind_'))
    for i in ids:
        shutil.copytree(d/i,final/i,copy_function=shutil.copyfile)
    shutil.rmtree(d)
    shutil.copyfile(HERE/'reader_rules.txt',final/'README.txt')
    template={'decisions':[dict(anon_id=i,action='',sign='',support_planes=[],edge='',measurability='',evidence='',alternative='',rationale='') for i in ids]}
    dump(final/'response_template.json',template)
    for p in final.rglob('*'):
        if p.is_file():
            p.chmod(0o400)
        else:
            p.chmod(0o500)
    dump(ADMIN/'map.json',rows)
    dump(ADMIN/'source_hashes.json',{'positions':sha(src),'inputs':provenance,'mask_generation':sha(DATA/'feedback-study-v2/whole/code/organ.py')})
    dump(ADMIN/'materials.json',{'packet':str(final),'files':{str(p.relative_to(final)):sha(p) for p in sorted(final.rglob('*')) if p.is_file()},'map_sha256':sha(ADMIN/'map.json'),'source_hashes_sha256':sha(ADMIN/'source_hashes.json'),'rules_sha256':sha(HERE/'reader_rules.txt'),'prepare_sha256':sha(Path(__file__))})
    for p in ADMIN.iterdir():
        p.chmod(0o400)
    print(final)
if __name__=='__main__':
    main()

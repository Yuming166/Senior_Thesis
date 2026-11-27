"""Publish four-source reader crops with independent shuffled arms and randomized site order."""
import collections
import hashlib
import json
import os
from pathlib import Path
import secrets
import shutil
import tarfile
import tempfile

import nibabel as nib
import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1]
ADMIN = HERE / 'admin'
RULES = HERE / 'reader_rules.txt'
FONT = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', 16)
BG = (24, 26, 29)
LABELS = ('LD', 'A', 'B', 'C')
OFFSETS = np.arange(-8, 9)


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def dump(path, ob):
    path.write_text(json.dumps(ob, ensure_ascii=False, indent=2)+'\n')
    path.chmod(0o400)


def tile(data, window, width, height, difference=False):
    value = data.astype(float)
    if difference:
        a = np.clip(value/6, -1, 1)
        rgb = np.stack((1+np.minimum(a,0), 1-abs(a), 1-np.maximum(a,0)), -1)
        pic = Image.fromarray((255*rgb).round().astype('uint8'))
    else:
        a = np.clip((value-75)/window + .5, 0, 1)
        pic = Image.fromarray((255*a).round().astype('uint8')).convert('RGB')
    pic = pic.resize((width,height), Image.Resampling.NEAREST)
    rows = ImageDraw.Draw(pic)
    for line in [(width//2,0,width//2,3),(width//2,height-4,width//2,height-1),
                 (0,height//2,3,height//2),(width-4,height//2,width-1,height//2)]:
        rows.line(line, fill=(255,184,58), width=1)
    return pic


def axial(path, cubes, names, offsets, window, px, title, diff=False):
    w,h = px,px
    step = w+5
    margin,top = 52,51
    im = Image.new('RGB',(margin+len(offsets)*step,top+len(cubes)*(h+5)),BG)
    d = ImageDraw.Draw(im)
    d.text((5,1),title,font=FONT,fill='white')
    for i,k in enumerate(offsets):
        d.text((margin+i*step,26),f'z {k:+d}',font=FONT,fill='white')
    for j,(name,cube) in enumerate(zip(names,cubes)):
        y=top+j*(h+5)
        d.text((3,y+h//2-9),name,font=FONT,fill='white')
        for i,k in enumerate(offsets):
            im.paste(tile(cube[k+8],window,w,h,diff),(margin+i*step,y))
    im.save(path)


def sections(path, cubes, spacing):
    sx,sy,sz=spacing
    rows,cols=cubes[0].shape[1:]
    width=255
    heights = [round(width*17*sz/L) for L in (cols*sx,rows*sy)]
    space=max(heights)+6
    im=Image.new('RGB',(580,50+space*4),BG)
    d=ImageDraw.Draw(im)
    for i,label in enumerate(('x-z through center','y-z through center')):
        d.text((50+265*i,2),label,font=FONT,fill='white')
    d.text((50,24),'L75 W160   |   z -8 to +8 downward   |   2 mm / slice',font=FONT,fill='white')
    for j,(name,cube) in enumerate(zip(LABELS,cubes)):
        y=50+j*space
        d.text((4,y+space//2-9),name,fill='white',font=FONT)
        for i,img in enumerate([cube[:,rows//2,:],cube[:,:,cols//2]]):
            im.paste(tile(img,160,width,heights[i]),(50+i*265,y))
    im.save(path)


def package_site(out, cubes, spacing):
    out.mkdir()
    np.savez_compressed(out/'native.npz',**dict(zip(LABELS,cubes)),spacing_xyz_mm=spacing,offsets=OFFSETS)
    axial(out/'central.png',cubes,LABELS,range(-2,3),100,157,'Core five slices   |   measured LD and three candidates   |   L75 W100   |   60 mm')
    axial(out/'negative.png',cubes,LABELS,range(-8,-2),160,126,'Extended slices   |   L75 W160   |   60 mm')
    axial(out/'positive.png',cubes,LABELS,range(3,9),160,126,'Extended slices   |   L75 W160   |   60 mm')
    sections(out/'sections.png',cubes,spacing)
    cy,cx=np.array(cubes[0].shape[1:])//2
    hy,hx=round(14/spacing[1]),round(14/spacing[0])
    local=[a[:,cy-hy:cy+hy+1,cx-hx:cx+hx+1] for a in cubes]
    axial(out/'detail.png',local,LABELS,range(-2,3),80,157,'Core detail   |   L75 W80   |   28 mm')
    a,b,c=[arr.astype(np.float32) for arr in local[1:]]
    axial(out/'difference.png',[b-a,c-a,c-b],['B-A','C-A','C-B'],range(-2,3),None,157,
          '28 mm   |   blue = -6 HU    white = 0 HU    red = +6 HU    |    clipped beyond +/-6 HU',True)


def main():
    os.umask(0o077)
    assert not (ADMIN/'map.json').exists()
    source_sites=DATA/'hu-oracle-seven-v1/sites/sites.json'
    case_sites=json.loads(source_sites.read_text())['cases']
    prior_path=DATA/'hu-contour-seven-v2/blind/decoded_actions.json'
    prior={(case,row['id'],row['place']):row['action'] for case,group in json.loads(prior_path.read_text())['cases'].items() for row in group}
    rng=secrets.SystemRandom()
    mapping=[]
    seen=set()
    hashes={}
    stage=Path(tempfile.mkdtemp(prefix='review_build_'))
    for case, sites in case_sites.items():
        paths={'LD':DATA/'detectors-v1/ct'/f'{case}.nii',
               'base':DATA/'hu-agent-paired-v3/generator'/f'{case}-baseline.nii.gz',
               'old':DATA/'hu-contour-seven-v2/generator'/f'{case}-old.nii.gz',
               'new':DATA/'hu-contour-seven-v2/generator'/f'{case}-uniform.nii.gz'}
        sources={k:nib.load(v) for k,v in paths.items()}
        ct=sources['LD']
        assert all(x.shape==ct.shape and np.allclose(x.affine,ct.affine,rtol=0,atol=0.001) for x in sources.values())
        spacing=np.asarray(ct.header.get_zooms()[:3],dtype=float)
        assert np.isclose(spacing[2],2)
        hw,hh=map(int,np.rint(30/spacing[:2]))
        volumes={k:np.asanyarray(v.dataobj) for k,v in sources.items()}
        hashes[case]={str(v.relative_to(DATA)):sha(v) for v in paths.values()}
        for s in sites:
            for place,prefix in [('target',''),('sham','sham_')]:
                aid=secrets.token_hex(4).upper()
                assert aid not in seen
                seen.add(aid)
                opts=['base','old','new']
                rng.shuffle(opts)
                x,y,z=int(s[prefix+'x']),int(s[prefix+'y']),int(s['z'])
                assert min(x-hw,y-hh,z-8)>=0 and x+hw<ct.shape[0] and y+hh<ct.shape[1] and z+8<ct.shape[2]
                sl=np.s_[x-hw:x+hw+1,y-hh:y+hh+1,z-8:z+9]
                cubes=[volumes[n][sl].T for n in ['LD',*opts]]
                assert all(v.shape==(17,2*hh+1,2*hw+1) and np.isfinite(v).all() for v in cubes)
                package_site(stage/aid,cubes,spacing)
                options=dict(zip(LABELS[1:],opts))
                pending=next(key for key,value in options.items() if value==prior[case,s['id'],place])
                mapping.append(dict(case=case,id=s['id'],place=place,anon_id=aid,options=options,pending=pending))
        del volumes,cubes
    assert len(seen)==14
    rng.shuffle(mapping)
    final=Path(tempfile.mkdtemp(prefix='ct_review_'))
    for row in mapping:
        aid=row['anon_id']
        shutil.copytree(stage/aid,final/aid,copy_function=shutil.copyfile)
    shutil.rmtree(stage)
    shutil.copyfile(RULES,final/'README.txt')
    dump(final/'observations_template.json',{'observations':[dict(anon_id=r['anon_id'],ld_transition='',candidate_comparison='',supported=[]) for r in mapping]})
    dump(final/'response_template.json', {'decisions':[dict(anon_id=r['anon_id'],choice='',confidence='',reliable_difference=None,rationale='') for r in mapping]})
    for f in final.rglob('*'):
        f.chmod(0o400 if f.is_file() else 0o500)
    dump(ADMIN/'map.json',mapping)
    dump(ADMIN/'source_hashes.json',{'sites':sha(source_sites),'prior_decisions':sha(prior_path),'volumes':hashes})
    with tarfile.open(ADMIN/'packet.tar','w') as tar:
        for p in sorted(final.rglob('*')):
            tar.add(p,arcname=str(p.relative_to(final)),recursive=False)
    (ADMIN/'packet.tar').chmod(0o400)
    dump(ADMIN/'materials.json',{'packet':str(final),'files':{str(p.relative_to(final)):sha(p) for p in sorted(final.rglob('*')) if p.is_file()},
         'map_sha256':sha(ADMIN/'map.json'),'source_hashes_sha256':sha(ADMIN/'source_hashes.json'),'rules_sha256':sha(RULES),
         'packet_tar_sha256':sha(ADMIN/'packet.tar'),'prepare_sha256':sha(Path(__file__)),'decoder_sha256':sha(HERE/'freeze.py')})
    print(final,flush=True)

if __name__=='__main__':
    main()

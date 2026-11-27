"""Construct anonymous full-volume liver-window packets from registered CT using the original reader geometry."""
import concurrent.futures
import hashlib
import json
import random
import secrets
from pathlib import Path
from shutil import copyfile

import nibabel as nib
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT.parent
ADMIN = ROOT/'admin'
READER = ROOT/'reader'
PILOT = DATA/'blind-astra-v1'
ARMS = {
    'raw': DATA/'detectors-v1/ct/L143.nii',
    'routine': DATA/'detectors-full-v1/ct/L143.nii',
    **{a:DATA/'astra-gptimage-contrast-v2'/'reconstruction'/a/'ct/L143.nii' for a in ('quant1','quant2')},
    **{a:DATA/'astra-gptimage-feedback-v3'/'reconstruction'/a/'ct/L143.nii' for a in ('fb1','fb2','repeat1','repeat2')},
}
EDITED = {128,129,130,131}
SLABS = tuple((i,min(i+33,234)) for i in range(1,235,34))
FONTFILE = '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'


def sha(path):
    with path.open('rb') as h:
        return hashlib.file_digest(h, 'sha256').hexdigest()


def write_json(path, obj):
    temp = path.with_suffix('.stage')
    temp.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n')
    temp.replace(path)


def provenance(arm, raw, zindex):
    path=ARMS[arm]
    vol=nib.load(path)
    assert raw.shape==vol.shape==(512,512,234) and np.array_equal(raw.affine,vol.affine)
    d={'nifti_sha256':sha(path),'source':str(path)}
    if arm not in ('raw','routine'):
        changes = [n for n,k in zindex.items() if not np.array_equal(np.asarray(vol.dataobj[:,:,k]),np.asarray(raw.dataobj[:,:,k]))]
        assert set(changes)==EDITED,(arm,changes)
        d['changed_planes_vs_raw']=changes
    return arm,d


def render(task):
    (arm,start,stop),packet_id,zindex=task
    vol=nib.load(ARMS[arm])
    font=ImageFont.truetype(FONTFILE,17)
    small=ImageFont.truetype(FONTFILE,13)
    path=READER/packet_id
    path.mkdir(exist_ok=True)
    ids=list(range(max(1,start-1),min(234,stop+1)+1))
    images=[]
    for j in range(0,len(ids),9):
        plane_ids=ids[j:j+9]
        sheet=Image.new('L',(1650,((len(plane_ids)+2)//3)*543),28)
        draw=ImageDraw.Draw(sheet)
        for slot,i in enumerate(plane_ids):
            hu=np.asarray(vol.dataobj[:,:,zindex[i]],dtype=np.float32).T
            array=np.rint(np.clip((hu+20)/180,0,1)*255).astype('uint8')
            oy,ox=divmod(slot,3); ox=ox*550+30; oy=oy*543+25
            sheet.paste(Image.fromarray(array),(ox,oy))
            draw.text((ox+8,oy-23),f'Z {i:03}',font=font,fill=255)
            for tick in (128,256,384):
                draw.text((ox+tick-10,oy-17),str(tick),font=small,fill=207)
                draw.line((ox+tick,oy-4,ox+tick,oy-1),fill=224)
                draw.text((ox-28,oy+tick-8),str(tick),font=small,fill=207)
                draw.line((ox-4,oy+tick,ox-1,oy+tick),fill=224)
        dest=path/f'p{j//9+1}.jpg'
        sheet.save(dest,quality=92,subsampling=0)
        digest=sha(dest)
        if arm=='raw':
            archived=PILOT/'reader'/'S09'/f'S09_{start:03}_{stop:03}_{j//9+1}.jpg'
            assert digest==sha(archived),(str(archived),digest,sha(archived))
        images.append({'file':str(dest.relative_to(READER)),'sha256':digest})
    return {'id':packet_id,'alias':packet_id,'start':start,'stop':stop,'images':images}


def main():
    if (ADMIN/'plan.json').exists():
        raise SystemExit('A frozen plan already exists.')
    geometry=json.loads((PILOT/'admin/mapping.json').read_text())['S09']
    assert geometry['case']=='L143'
    zmm=json.loads(ARMS['raw'].with_suffix('.json').read_text())['z_mm']
    assert zmm==json.loads(ARMS['routine'].with_suffix('.json').read_text())['z_mm']
    zindex={n:next(k for k,u in enumerate(zmm) if abs(u-z)<.001) for n,(_,z,_,_) in enumerate(geometry['slices'],1)}
    assert len(set(zindex.values()))==len(zindex)==234
    groups={}
    links={arm:[] for arm in ARMS}
    for arm in ARMS:
        for start,stop in SLABS:
            context=set(range(max(1,start-1),min(234,stop+1)+1))
            source=arm if arm=='routine' or context & EDITED else 'raw'
            key=source,start,stop
            if key not in groups: groups[key]='P'+secrets.token_hex(5)
            links[arm].append(groups[key])
    assert len(groups)==20 and len(set(groups.values()))==20
    with concurrent.futures.ThreadPoolExecutor(max_workers=5) as pool:
        records=list(pool.map(render,[(key,alias,zindex) for key,alias in groups.items()]))
    raw=nib.load(ARMS['raw'])
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        p=dict(pool.map(lambda a:provenance(a,raw,zindex), ARMS))
    random.SystemRandom().shuffle(records)
    assert len({tuple(im['sha256'] for im in x['images']) for x in records})==len(records)
    prompt=(PILOT/'code/prompt.txt').read_text()
    assert prompt.count('low-dose ')==1
    (ROOT/'code/prompt.txt').write_text(prompt.replace('low-dose ',''))
    copyfile(PILOT/'code/schema.json',ROOT/'code/schema.json')
    write_json(ADMIN/'mapping.json',{'S09':geometry})
    write_json(ADMIN/'arm_packets.json',links)
    staged=ADMIN/'plan.ready'
    write_json(staged,records)
    files={k:sha(ROOT/k) for k in ['code/prompt.txt','code/schema.json','code/prepare_packets.py','admin/mapping.json','admin/arm_packets.json']}
    files['admin/plan.json']=sha(staged)
    freeze={'files_sha256':files,'sources':p,'packet_count':len(records),'covered_planes':234,
            'raw_check':'Every newly rendered raw JPEG is byte-identical to original blind read.',
            'geometry':'34 scored planes per slab; one plane on either side as context, clipped at volume ends. Every plane is shown at 512 native pixels before model ingestion, liver window WL70 WW180, 3x3 sheets. All arms have same slabs. Images are the registered, windowed CT fed to AtlasNet.',
            'sharing':'Byte-identical 230 native planes shared across raw and six enhanced volumes. Fresh reads only, no previous candidate reuse. Each full-dose slab independently rendered and read.'}
    write_json(ADMIN/'render_frozen.json',freeze)
    staged.replace(ADMIN/'plan.json')
    print('Frozen',len(records),'packets linked to',len(links),'whole volumes.',flush=True)


if __name__=='__main__':
    main()

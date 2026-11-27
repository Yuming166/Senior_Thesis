"""Administrator-only repackaging and a fresh random permutation at each location."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import secrets
import shutil
import tarfile
import tempfile
import numpy as np
import nibabel as nib
from scipy import ndimage as nd
from vessel_measure import evidence
from base_measure import ARMS

HERE=Path(__file__).resolve().parent
ADMIN=HERE/'admin'
PRIOR=HERE.parents[1]/'hu-toporeview-seven-v2/blind'
DATA=HERE.parents[1]
AUX=HERE.parent/'aux_model'
CODE=('base_measure.py','flood.cpp','admin/flood.so','vessel_measure.py','prepare.py','reader_rules.txt','method.txt','freeze.py')
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def load(p):return json.loads(p.read_text())
def freeze_json(p,value):
    data=json.dumps(value,ensure_ascii=False,indent=2)+'\n'
    with p.open('x') as f:f.write(data)
    p.chmod(0o400)
def code_hashes():return {n:sha(HERE/n) for n in CODE}
def freeze_gate():
    record={'code':code_hashes(),'prior':{n:sha(PRIOR/n) for n in ['decision_lock.json','locked_decisions.json','decoded_actions.json','admin/map.json','admin/materials.json','admin/coordinates.json']}}
    freeze_json(ADMIN/'pre_read_rules.json',record)
    return record

def check_img(im,reference):
    if len(im.shape)!=3 or im.shape!=reference.shape or not np.allclose(im.affine,reference.affine,atol=1e-3,rtol=0):
        raise ValueError('Auxiliary volume does not match the native three-dimensional LD grid')

def process(job):
    src,anon,order,location,case,folder=job
    out=folder/anon;out.mkdir()
    with np.load(src,allow_pickle=False) as n:
        raw={k:np.array(n[old]) for k,old in zip(ARMS,('LD',*order))}
        liver=np.array(n['liver_anatomy'],dtype=bool);spacing=np.asarray(n['spacing_xyz_mm'])
        assert np.array_equal(n['offsets'],np.arange(-8,9))
    shape=raw['LD'].shape;assert shape[0]==17 and len({a.shape for a in raw.values()})==1
    assert all(np.all(np.isfinite(a)) for a in raw.values())
    start=np.array(location['native_crop_start_xyz']);sz=np.array(shape[::-1]);stop=start+sz
    assert np.array_equal(start+sz//2,location['native_center_xyz'])
    ld=nib.load(DATA/'detectors-v1/ct'/f'{case}.nii')
    imgs=[nib.load(p) for p in (DATA/'feedback-study-v2/whole/organ'/f'{case}.nii.gz',AUX/f'{case}-prob.nii.gz',AUX/f'{case}-vessel.nii.gz')]
    for im in imgs:check_img(im,ld)
    assert np.allclose(spacing,ld.header.get_zooms()[:3],atol=1e-5,rtol=0)
    sl=tuple(slice(a,b) for a,b in zip(start,stop))
    native=np.asanyarray(ld.dataobj[sl]).T
    assert np.allclose(native,raw['LD'],atol=.001,rtol=0),'Native LD intensity check failed'
    pad=np.ceil(36/spacing).astype(int)
    lo=np.maximum(0,start-pad);hi=np.minimum(ld.shape,stop+pad)
    expanded=tuple(slice(a,b) for a,b in zip(lo,hi))
    inside=tuple(slice(a,b) for a,b in zip(start-lo,stop-lo))
    organ,prob,hard=[np.asanyarray(im.dataobj[expanded]) for im in imgs]
    assert set(np.unique(organ))<={0,1} and set(np.unique(hard))<={0,1}
    assert np.isfinite(prob).all() and prob.min()>=0 and prob.max()<=1
    assert np.array_equal(organ[inside].T,liver)
    core=(hard>0)|(prob>=.65)
    # If no vessel is present in the padded field, 36 mm is a conservative censored distance.
    dist=np.minimum(nd.distance_transform_edt(~core,sampling=spacing),36.) if core.any() else np.full(core.shape,36.,dtype='f')
    edge=nd.distance_transform_edt(np.pad(organ.astype(bool),1),sampling=spacing)[1:-1,1:-1,1:-1]
    def cut(a,dtype):return np.ascontiguousarray(a[inside].T,dtype=dtype)
    pairs=evidence(out,raw,liver,cut(edge,'f'),cut(prob,'f'),cut(hard,bool),cut(dist,'f'),spacing)
    return anon,{'native_crop_start_xyz':start.tolist(),'shape_zyx':shape,'spacing_xyz_mm':spacing.tolist(),'pair_count':len(pairs)}
def build():
    gate=load(ADMIN/'pre_read_rules.json');assert gate['code']==code_hashes()
    assert all(sha(PRIOR/n)==h for n,h in gate['prior'].items())
    assert not (ADMIN/'materials.json').exists() and not (ADMIN/'map.json').exists()
    prior_manifest=load(PRIOR/'admin/materials.json')
    prior_map=load(PRIOR/'admin/map.json')
    prior_decoded=load(PRIOR/'decoded_actions.json')
    assert sha(PRIOR/'locked_decisions.json')==prior_decoded['decision_sha256']==load(PRIOR/'decision_lock.json')['decision_sha256']
    assert sha(PRIOR/'admin/map.json')==prior_manifest['map_sha256']
    assert sha(PRIOR/'admin/coordinates.json')==load(PRIOR/'admin/source_hashes.json')['admin_coordinates']
    prev={(case,r['id'],r['place']):r['action'] for case,rows in prior_decoded['cases'].items() for r in rows}
    assert len(prev)==len(prior_map)==14
    locations=load(PRIOR/'admin/coordinates.json')
    cases=sorted({r['case'] for r in prior_map})
    assert len(cases)==4
    auxiliary={}
    for c in cases:
        auxiliary[c]={k:sha(AUX/f'{c}-{k}.nii.gz') for k in ['vessel','prob']}
    sources={'auxiliary_sha256':auxiliary,'prior_lock':gate['prior'],'native_inputs':{},'organ_inputs':{},'LD_inputs':{}}
    folder=Path(tempfile.mkdtemp(prefix='nvlocal_'))
    jobs=[];maprows=[];rng=secrets.SystemRandom()
    for entry in prior_map:
        c,i,place,oldid=[entry[n] for n in ('case','id','place','anon_id')]
        old=Path(prior_manifest['packet'])/oldid/'native.npz'
        assert sha(old)==prior_manifest['files'][oldid+'/native.npz']
        sources['native_inputs'][oldid]=sha(old)
        if c not in sources['organ_inputs']:
            sources['organ_inputs'][c]=sha(DATA/'feedback-study-v2/whole/organ'/f'{c}.nii.gz')
            sources['LD_inputs'][c]=sha(DATA/'detectors-v1/ct'/f'{c}.nii')
        anon=secrets.token_hex(5).upper()
        assert anon not in [r['anon_id'] for r in maprows]
        order=list('ABC');rng.shuffle(order)
        opts={k:entry['options'][o] for k,o in zip('ABC',order)}
        pending=next(k for k,act in opts.items() if act==prev[c,i,place])
        maprows.append(dict(case=c,id=i,place=place,anon_id=anon,options=opts,pending=pending))
        jobs.append((old,anon,order,locations[oldid],c,folder))
    rng.shuffle(jobs);rng.shuffle(maprows)
    # Worker directory is out of the blind reader's view until all files have been hashed.
    with ProcessPoolExecutor(max_workers=4) as ex:coords=dict(ex.map(process,jobs))
    assert all(sha(AUX/f'{c}-{k}.nii.gz')==h for c,files in auxiliary.items() for k,h in files.items())
    assert gate['code']==code_hashes()
    shutil.copyfile(HERE/'reader_rules.txt',folder/'README.txt')
    shutil.copyfile(HERE/'method.txt',folder/'method.txt')
    freeze_json(folder/'observations_template.json',{'observations':[dict(anon_id=r['anon_id'],ld_transition='',vessel_assessment='',boundary_assessment='',candidate_comparison='',supported=[]) for r in maprows]})
    freeze_json(folder/'response_template.json',{'decisions':[dict(anon_id=r['anon_id'],choice='',confidence='',reliable_difference=None,rationale='') for r in maprows]})
    for p in folder.rglob('*'):p.chmod(0o400 if p.is_file() else 0o500)
    freeze_json(ADMIN/'map.json',maprows)
    freeze_json(ADMIN/'coordinates.json',coords)
    sources['admin_coordinates']=sha(ADMIN/'coordinates.json')
    freeze_json(ADMIN/'source_hashes.json',sources)
    with tarfile.open(ADMIN/'packet.tar','x') as tar:
        for p in sorted(folder.rglob('*')):tar.add(p,arcname=str(p.relative_to(folder)),recursive=False)
    (ADMIN/'packet.tar').chmod(0o400)
    freeze_json(ADMIN/'materials.json',{'packet':str(folder),'files':{str(p.relative_to(folder)):sha(p) for p in sorted(folder.rglob('*')) if p.is_file()},
        'map_sha256':sha(ADMIN/'map.json'),'source_hashes_sha256':sha(ADMIN/'source_hashes.json'),'packet_tar_sha256':sha(ADMIN/'packet.tar'),
        'rules_sha256':sha(HERE/'reader_rules.txt'),'decoder_sha256':sha(HERE/'freeze.py'),'code':gate['code'],'method_attestation':sha(ADMIN/'pre_read_rules.json')})
    print(folder,flush=True)

if __name__=='__main__':
    os.umask(0o077)
    parser=argparse.ArgumentParser()
    parser.add_argument('command',choices=['freeze','build'])
    mode=parser.parse_args().command
    if mode=='freeze':freeze_gate()
    else:build()

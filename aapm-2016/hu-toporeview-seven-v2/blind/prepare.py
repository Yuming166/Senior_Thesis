"""Administrative packaging. No location identity enters the independent measurement routine."""
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import secrets
import shutil
import sys
import tarfile
from concurrent.futures import ProcessPoolExecutor

import nibabel as nib
import numpy as np
from scipy import ndimage as nd

from measure import ARMS,evidence

HERE=Path(__file__).resolve().parent
DATA=HERE.parents[1]
ADMIN=HERE/'admin'
PRIOR=DATA/'hu-postreview-seven-v1/blind'

def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def dump(path,ob):
    path.write_text(json.dumps(ob,ensure_ascii=False,indent=2)+'\n')
    path.chmod(0o400)
def load(path):return json.loads(path.read_text())

def run_job(job):
    old,letter_order,coords,case,anon,folder,spacing,organpath=job
    dst=folder/anon;dst.mkdir()
    with np.load(old,allow_pickle=False) as data:
        raw={k:np.array(data[oldletter]) for k,oldletter in zip(ARMS,['LD',*letter_order])}
        assert np.array_equal(data['offsets'],np.arange(-8,9))
        assert np.allclose(data['spacing_xyz_mm'],spacing)
    assert len({a.shape for a in raw.values()})==1
    assert all(np.isfinite(a).all() for a in raw.values())
    shape=raw['LD'].shape;assert shape[0]==17
    half=np.array(shape[::-1])//2
    organimg=nib.load(organpath);ldimg=nib.load(DATA/'detectors-v1/ct'/f'{case}.nii')
    assert organimg.shape==ldimg.shape and np.allclose(organimg.affine,ldimg.affine,atol=.001,rtol=0)
    # No tumor/vessel mask allowed; this source is binary liver anatomy.
    pad=np.ceil(36/np.asarray(spacing)).astype(int)
    shape_xyz=np.array(organimg.shape);coords=np.asarray(coords)
    low=np.maximum(0,coords-half-pad);high=np.minimum(shape_xyz,coords+half+pad+1)
    volume_slice=tuple(slice(a,b) for a,b in zip(low,high))
    organ=np.asanyarray(organimg.dataobj[volume_slice])
    assert set(np.unique(organ)).issubset({0,1}), 'Organ label must be binary'
    organ=organ!=0
    distance=nd.distance_transform_edt(np.pad(organ,1),sampling=spacing)[1:-1,1:-1,1:-1]
    center=coords-low
    sl=tuple(slice(a-b,a+b+1) for a,b in zip(center,half))
    crop=np.ascontiguousarray(organ[sl].T);edge=np.ascontiguousarray(distance[sl].T,dtype='f')
    assert crop.shape==shape
    np.savez_compressed(dst/'native.npz',**raw,spacing_xyz_mm=spacing,offsets=np.arange(-8,9),liver_anatomy=crop)
    rows=evidence(dst,raw,crop,edge,np.asarray(spacing))
    return anon,dict(native_center_xyz=coords.tolist(),native_crop_start_xyz=(coords-half).tolist(),shape_zyx=shape,spacing_xyz_mm=spacing,LD_pairs=rows)

def main(folder):
    os.umask(0o077)
    folder=folder.resolve()
    assert folder.is_dir() and not any(folder.iterdir()) and not (ADMIN/'map.json').exists()
    code={f:sha(HERE/f) for f in ['prepare.py','measure.py','flood.cpp','admin/flood.so','freeze.py','method.txt','reader_rules.txt']}
    freeze=ADMIN/'pre_read_rules.json';dump(freeze,code)
    oldman=load(PRIOR/'admin/materials.json');priorrows=load(PRIOR/'admin/map.json');prev=load(PRIOR/'decoded_actions.json')
    prevby={(c,r['id'],r['place']):r['action'] for c,rows in prev['cases'].items() for r in rows}
    inputs=DATA/'hu-oracle-seven-v1/sites/sites.json'
    registry={(c,s['id']):s for c,sites in load(inputs)['cases'].items() for s in sites}
    mapping=[]; jobs=[]; source={'old_materials':sha(PRIOR/'admin/materials.json'),'old_lock':sha(PRIOR/'decision_lock.json'),'old_decoded':sha(PRIOR/'decoded_actions.json'),'old_map':sha(PRIOR/'admin/map.json'),'sites':sha(inputs),'native_inputs':{},'organ_inputs':{}}
    assert sha(PRIOR/'admin/map.json')==oldman['map_sha256']
    assert sha(PRIOR/'locked_decisions.json')==prev['decision_sha256']
    rng=secrets.SystemRandom()
    for row in priorrows:
        c=row['case'];oid=row['anon_id'];place=row['place'];i=row['id'];s=registry[c,i]
        sourcefile=Path(oldman['packet'])/oid/'native.npz'
        h=sha(sourcefile);assert h==oldman['files'][oid+'/native.npz'];source['native_inputs'][oid]=h
        organ=DATA/'feedback-study-v2/whole/organ'/f'{c}.nii.gz'
        if c not in source['organ_inputs']:source['organ_inputs'][c]=sha(organ)
        pref='' if place=='target' else 'sham_'
        coords=[int(s[pref+'x']),int(s[pref+'y']),int(s['z'])]
        sp=list(map(float,nib.load(organ).header.get_zooms()[:3]))
        anon=secrets.token_hex(4).upper();assert anon not in [r['anon_id'] for r in mapping]
        order=list('ABC');rng.shuffle(order);opts={k:row['options'][o] for k,o in zip('ABC',order)}
        pending=next(k for k,v in opts.items() if v==prevby[c,i,place])
        mapping.append(dict(case=c,id=i,place=place,anon_id=anon,options=opts,pending=pending))
        jobs.append((sourcefile,order,coords,c,anon,folder,sp,organ))
    rng.shuffle(mapping);rng.shuffle(jobs); assert len(mapping)==14
    with ProcessPoolExecutor(max_workers=4) as executor:
        metadata=dict(executor.map(run_job,jobs))
    shutil.copyfile(HERE/'reader_rules.txt',folder/'README.txt')
    shutil.copyfile(HERE/'method.txt',folder/'method.txt')
    dump(folder/'observations_template.json',{'observations':[dict(anon_id=r['anon_id'],ld_transition='',candidate_comparison='',supported=[]) for r in mapping]})
    dump(folder/'response_template.json',{'decisions':[dict(anon_id=r['anon_id'],choice='',confidence='',reliable_difference=None,rationale='') for r in mapping]})
    for p in folder.rglob('*'):p.chmod(0o400 if p.is_file() else 0o500)
    dump(ADMIN/'map.json',mapping)
    dump(ADMIN/'coordinates.json',metadata)
    source['admin_coordinates']=sha(ADMIN/'coordinates.json');dump(ADMIN/'source_hashes.json',source)
    with tarfile.open(ADMIN/'packet.tar','w') as tar:
        for p in sorted(folder.rglob('*')):tar.add(p,arcname=str(p.relative_to(folder)),recursive=False)
    (ADMIN/'packet.tar').chmod(0o400)
    assert {f:sha(HERE/f) for f in code}==code
    dump(ADMIN/'materials.json',{'packet':str(folder),'files':{str(p.relative_to(folder)):sha(p) for p in sorted(folder.rglob('*')) if p.is_file()},'map_sha256':sha(ADMIN/'map.json'),'source_hashes_sha256':sha(ADMIN/'source_hashes.json'),'rules_sha256':sha(HERE/'reader_rules.txt'),'packet_tar_sha256':sha(ADMIN/'packet.tar'),'decoder_sha256':sha(HERE/'freeze.py'),'code':code,'method_attestation':sha(freeze)})
    print(folder,flush=True)

if __name__=='__main__':main(Path(sys.argv[1]))

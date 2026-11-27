"""Generate paired integer-HU whole-liver volumes using patient-held-out weights."""
import argparse
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import sys

import nibabel as nib
import numpy as np
from scipy import ndimage as ndi
import torch

OUT = Path(__file__).resolve().parent
STUDY = OUT.parent
DATA = STUDY.parent
CT = DATA / 'detectors-v1/ct'
OLD = DATA / 'feedback-study-v2/whole'
MODEL = DATA / 'feedback-study-v2/model'
V2 = DATA / 'agent-guided-v2/render/run.py'
SPEC = importlib.util.spec_from_file_location('v2_sampler_local', V2)
v2 = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(v2)
sampler = v2.pilot
strong = v2.strong
ACTIONS = {'protect': (0.35, 8.0), 'weak': (0.5, 12.0)}
assert dict(sampler.ACTIONS) == ACTIONS
CASES = sorted(p.stem for p in CT.glob('L*.nii'))
assert len(CASES) == 10

def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()

def save_json(path, data):
    tmp = path.with_suffix('.partial')
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False, ensure_ascii=False) + '\n')
    tmp.replace(path)

def weights_audit():
    audit = {}
    for path in sorted(MODEL.glob('strong_fold*.pt')):
        ck = torch.load(path, map_location='cpu', weights_only=True)
        train, held = ck['train'], ck['held']
        assert len(train) == len(held) == 5 and set(train).isdisjoint(held)
        assert sorted(train + held) == CASES
        for case in held:
            assert case not in audit
            audit[case] = {'file':str(path), 'sha256':sha(path), 'train':train,
                           'held':held, 'training_steps':ck['steps'],
                           'target_absent_from_training':case not in train}
    assert sorted(audit) == CASES
    return audit

def freeze(audit):
    record = {'geometry':'Native detector-v1 quarter-dose NIfTI voxel (x,y,z), zero based, unchanged affine',
              'old_baseline':str(OLD/'first/ct'), 'anatomical_mask':str(OLD/'organ'),
              'seed':'100000*integer_patient_number + native_z, NumPy default_rng consumes integers(4) before first normal field; standard_normal float32',
              'inverse_diffusion_levels':list(strong.TIMES), 'actions_fraction_and_cap_hu':ACTIONS,
              'control':'V2 final two diffusion updates (0.5,1.0) and maximum pointwise allowance across overlapping controls; V2 cosine disc at native plane offsets. Liver blend and integer-HU export. Final integer clamp floors the exact tier allowance relative to stored integer baseline, ensuring movement is towards measured low dose.',
              'anatomical_blend':'Native liver mask plus 6 mm in-plane margin weighted 1, cosine to 0 at 12 mm; unsegmented axial planes kept as raw LD.',
              'source_code':{str(p):sha(p) for p in [Path(__file__), V2, sampler.__file__ and Path(sampler.__file__), MODEL/'strong.py', OLD/'code/render.py']},
              'patients':audit}
    path = OUT/'method-and-folds.json'
    if path.exists():
        assert json.loads(path.read_text()) == json.loads(json.dumps(record))
    else:
        save_json(path, record)
    return sha(path)

def derive_grid(ct, organ, z, spacing):
    mask = organ[:,:,z]
    x,y = np.where(mask)
    pad = int(np.ceil(18/min(spacing)))
    sl = (slice(max(0,x.min()-pad),min(ct.shape[0],x.max()+pad+1)),
          slice(max(0,y.min()-pad),min(ct.shape[1],y.max()+pad+1)))
    dist = ndi.distance_transform_edt(~mask[sl], sampling=spacing)
    mix = (.5 + .5*np.cos(np.pi*np.clip(dist-6,0,6)/6)).astype('float32')
    return sl, mix

def predict(ct, case, z, sl, model, device):
    q_np = np.stack([ct[sl + (np.clip(k,0,ct.shape[-1]-1),)] for k in (z-1,z,z+1)])[None].astype('float32')
    q = torch.from_numpy(q_np).to(device)
    seed = 100000*int(case[1:]) + int(z)
    rng = np.random.default_rng(seed)
    rng.integers(4)
    noise = torch.from_numpy(rng.standard_normal((1,1,*q_np.shape[-2:]),dtype='float32')).to(device)
    return q,noise,strong.synth(model,q,noise)

def quantize(src, mix, pred):
    return np.rint(np.clip(src+mix*(pred-src),-32768,32767)).astype('int16')

def tensor_slice(t):
    return t[0,0].float().cpu().numpy()

def read_files(case):
    raw_path=CT/(case+'.nii')
    ct=nib.load(raw_path)
    mask_path=OLD/'organ'/(case+'.nii.gz')
    organ=nib.load(mask_path)
    assert ct.shape == organ.shape and np.allclose(organ.affine,ct.affine,atol=0.001)
    assert ct.get_data_dtype()==np.dtype('int16')
    return ct,np.asarray(ct.dataobj),np.asarray(organ.dataobj).astype(bool),raw_path,mask_path

def save_nifti(out,ct,path):
    tmp=path.with_name(path.name.replace('.nii.gz','.partial.nii.gz'))
    vol=nib.Nifti1Image(out,ct.affine,ct.header.copy())
    nib.save(vol,tmp)
    check=nib.load(tmp)
    assert np.array_equal(check.affine,ct.affine)
    assert check.get_data_dtype() == np.dtype('int16') and np.array_equal(np.asarray(check.dataobj),out)
    tmp.replace(path)

@torch.inference_mode()
def baseline(case,model,device,method,fold):
    ct,raw,organ,raw_path,mask_path=read_files(case)
    old_path=OLD/'first/ct'/(case+'.nii')
    old_vol=nib.load(old_path)
    assert old_vol.shape == raw.shape and np.array_equal(old_vol.affine,ct.affine)
    old=np.asarray(old_vol.dataobj)
    out=raw.copy(order='F')
    spacing=ct.header.get_zooms()[:2]
    planes=np.flatnonzero(organ.any(axis=(0,1))).tolist()
    liver_vox,liver_changed,abs_sum,signed_sum,total_support=0,0,0,0,0
    maxdiff=0
    for z in planes:
        sl,mix=derive_grid(raw,organ,z,spacing)
        q,noise,base=predict(raw,case,z,sl,model,device)
        hu=tensor_slice(base)
        assert np.isfinite(hu).all()
        raw_crop=raw[sl+(z,)].astype(np.float32)
        b=quantize(raw_crop,mix,hu)
        assert np.array_equal(b[mix==0],raw_crop[mix==0])
        out[sl+(z,)]=b
        inside=organ[sl+(z,)]
        err=b.astype('int32')-raw_crop.astype('int32')
        dx=err[inside]
        liver_vox+=int(inside.sum())
        liver_changed+=int(np.count_nonzero(dx))
        abs_sum+=int(np.abs(dx).sum())
        signed_sum+=int(dx.sum())
        maxdiff=max(maxdiff,int(np.abs(dx).max()))
        total_support+=int((mix>0).sum())
    old_mismatch=int(np.count_nonzero(out!=old))
    # Reuse old blind first only if complete full-volume regeneration is identical.
    result=old if old_mismatch==0 else out
    path=OUT/f'{case}-baseline.nii.gz'
    save_nifti(result,ct,path)
    report={'case':case,'variant':'baseline','shape_xyz':ct.shape,'affine':ct.affine.tolist(),
            'spacing_xyz_mm':list(map(float,ct.header.get_zooms()[:3])),
            'method_sha256':method, 'fold':Path(fold['file']).name, 'checkpoint_sha256':fold['sha256'],
            'input_sha256':sha(raw_path),'liver_mask_sha256':sha(mask_path),
            'old_blind_first_sha256':sha(old_path),'old_blind_first_mismatched_voxels':old_mismatch,
            'old_blind_first_reused':old_mismatch==0,'recomputed_all_liver_slices':planes,
            'liver_mask_voxels':liver_vox,'liver_changed_voxels_vs_ld':liver_changed,
            'liver_mean_abs_change_vs_ld_hu':abs_sum/liver_vox,
            'liver_mean_signed_change_vs_ld_hu':signed_sum/liver_vox,
            'liver_max_abs_change_vs_ld_hu':maxdiff,'blend_support_voxels':total_support,
            'outside_anatomic_blend_changed_vs_ld':0,'dtype':'int16 HU',
            'output_sha256':sha(path),'device':str(device),'torch':str(torch.__version__)}
    save_json(OUT/f'{case}-baseline-qc.json',report)
    print(case,'baseline planes',len(planes),'old mismatch',old_mismatch,'MAE inside',round(abs_sum/liver_vox,2),flush=True)

def check_controls(path):
    payload=json.loads(path.read_text())
    cases=payload['cases']
    assert set(cases)==set(CASES)
    for case,rows in cases.items():
        shape=nib.load(CT/(case+'.nii')).shape
        assert len(set(row['id'] for row in rows))==len(rows)
        for row in rows:
            assert row['action'] in ACTIONS
            assert math.isfinite(row['x']) and 0<=row['x']<shape[0]
            assert math.isfinite(row['y']) and 0<=row['y']<shape[1]
            assert type(row['z']) is int and 0<=row['z']<shape[2]
            assert math.isfinite(row['radius_mm']) and row['radius_mm']>0
            assert row['planes'] and all(type(p) is int and -2<=p<=2 for p in row['planes'])
    return cases,sha(path)

def weights_on_slice(rows,z,sl,sx,sy):
    xx,yy=np.ogrid[sl]
    shape=(xx.shape[0],yy.shape[1])
    maps={a:np.zeros(shape,'float32') for a in ACTIONS}
    for row in rows:
        if z-row['z'] not in row['planes']:
            continue
        d=np.hypot((xx-row['x'])*sx,(yy-row['y'])*sy)/row['radius_mm']
        weight=(.5+.5*np.cos(np.pi*np.clip(2*d-1,0,1))).astype('float32')
        weight[d>=1]=0
        np.maximum(maps[row['action']],weight,out=maps[row['action']])
    return maps

@torch.inference_mode()
def guided(case,rows,guidance_hash,model,device,method,fold):
    ct,raw,organ,_,_=read_files(case)
    base_path=OUT/f'{case}-baseline.nii.gz'
    base_qc=json.loads((OUT/f'{case}-baseline-qc.json').read_text())
    assert base_qc['output_sha256']==sha(base_path) and base_qc['method_sha256']==method
    base=np.asarray(nib.load(base_path).dataobj)
    out=base.copy(order='F')
    spacing=ct.header.get_zooms()[:2]
    requested=sorted({r['z']+p for r in rows for p in r['planes']})
    processed=[]
    support_total=0
    global_changed=0
    abs_change_sum=0
    max_delta=0
    prefinal_changed=0
    tier_changed={'protect_only':0,'weak_only':0,'overlap':0}
    per_plane=[]
    for z in requested:
        if z<0 or z>=raw.shape[-1] or not organ[:,:,z].any():
            continue
        sl,mix=derive_grid(raw,organ,z,spacing)
        maps=weights_on_slice(rows,z,sl,*spacing)
        sup=(np.maximum(*maps.values())>0)&(mix>0)
        if not sup.any():
            continue
        q,noise,base_full=predict(raw,case,z,sl,model,device)
        src=raw[sl+(z,)].astype('float32')
        stored=base[sl+(z,)]
        replay=quantize(src,mix,tensor_slice(base_full))
        assert np.array_equal(stored,replay),(case,z,'baseline replay mismatch')
        controls={key:torch.from_numpy(w[None,None]).to(device) for key,w in maps.items()}
        val,_,bound,last=sampler.guided_estimate(model,q,noise,controls,base_full)
        hu=tensor_slice(val)
        sampler.evaluate_plane(tensor_slice(base_full),hu,src,tensor_slice(bound),sup|(np.maximum(*maps.values())>0))
        changed_prefinal=int(np.count_nonzero((tensor_slice(last)!=tensor_slice(base_full))[sup]))
        prefinal_changed+=changed_prefinal
        rendered=quantize(src,mix,hu)
        gap=src.astype(np.int32)-stored.astype(np.int32)
        cap=np.maximum(*[w*np.minimum(frac*np.abs(gap),limit) for (a,(frac,limit)),w in zip(ACTIONS.items(),maps.values())])
        allowed=np.floor(cap).astype(np.int32)
        move=np.clip((rendered.astype(np.int32)-stored.astype(np.int32))*np.sign(gap),0,allowed)
        delta=move*np.sign(gap)
        new=(stored.astype(np.int32)+delta).astype(np.int16)
        assert np.array_equal(stored[~sup],new[~sup])
        assert np.all(delta*np.sign(gap)>=0) and np.all(np.abs(delta)<=np.abs(gap))
        assert np.all(np.abs(delta)<=cap)
        out[sl+(z,)]=new
        processed.append(z)
        absolute=np.abs(delta)
        n=int(np.count_nonzero(delta))
        total=int(sup.sum())
        maximum=int(absolute.max())
        support_total+=total
        global_changed+=n
        abs_change_sum+=int(absolute.sum())
        max_delta=max(max_delta,maximum)
        st,we=maps['protect']>0,maps['weak']>0
        for tier,tiermask in [('protect_only',st&~we),('weak_only',we&~st),('overlap',we&st)]:
            tier_changed[tier]+=int(np.count_nonzero(delta[tiermask]))
        per_plane.append({'z':z,'support_voxels':total,'changed_voxels':n,'max_abs_delta_hu':maximum,'same_seed_baseline_replay_voxel_identical':True})
    assert np.count_nonzero(out!=base)==global_changed
    path=OUT/f'{case}-guided.nii.gz'
    save_nifti(out,ct,path)
    report={'case':case,'variant':'guided','method_sha256':method,'control_sha256':guidance_hash,
            'baseline_sha256':base_qc['output_sha256'],'checkpoint_sha256':fold['sha256'],
            'actions':len(rows),'actions_by_tier':{key:sum(r['action']==key for r in rows) for key in ACTIONS},
            'requested_z':requested,'replayed_z':processed,'per_plane':per_plane,
            'support_voxels':support_total,'changed_voxels':global_changed,'by_tier_changed_voxels':tier_changed,
            'changed_voxels_outside_control_support':0,'voxels_moving_away_or_past_raw_ld':0,
            'voxels_exceeding_grid_tier_hu_limit':0,
            'last_prediction_before_final_control_changed_voxels_on_support':prefinal_changed,
            'max_abs_delta_hu':max_delta,'mean_abs_delta_on_support_hu':abs_change_sum/support_total if support_total else None,
            'bg_outside_control_byte_identical':True,'same_seed_and_checkpoint_verified_on_all_guided_slices':True,
            'identical_affine_and_voxel_grid_to_ld':True,'output_sha256':sha(path)}
    save_json(OUT/f'{case}-guided-qc.json',report)
    print(case,'guided',len(rows),'instructions',global_changed,'changed; max HU',max_delta,flush=True)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=['baseline','guided','lock'])
    parser.add_argument('--case',nargs='+',default=CASES,choices=CASES)
    parser.add_argument('--device',default='cuda:0')
    args=parser.parse_args()
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision('high')
    torch.backends.cudnn.benchmark=False
    device=torch.device(args.device)
    if device.type=='cuda':
        torch.cuda.set_per_process_memory_fraction(.055,device)
    audit=weights_audit()
    method=freeze(audit)
    if args.stage=='lock':
        return
    if args.stage=='guided':
        controls,control_hash=check_controls(STUDY/'roles/guidance.json')
    for case in args.case:
        checkpoint=audit[case]
        model=strong.load_for(case,device)
        if args.stage=='baseline':
            baseline(case,model,device,method,checkpoint)
        else:
            guided(case,controls[case],control_hash,model,device,method,checkpoint)

if __name__=='__main__':
    main()

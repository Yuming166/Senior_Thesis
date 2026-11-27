"""Contour and signed-contrast conditioning for a patient-held-out residual diffusion sampler."""
import argparse
import csv
import fcntl
import json
import os
import sys
from pathlib import Path

sys.dont_write_bytecode=True
import nibabel as nib
import numpy as np
from scipy import ndimage
import torch
from old import H,V,S,anchors,init,link,paired

SELECTION=H.parent/'blind/decoded_actions.json'
RULES=H/'frozen-method.txt'
ARMS=('old','uniform','adaptive')

def read(path):
    return json.loads(path.read_text())

def gaussian_in_liver(image,mask,noise,ring,spacing,scale):
    bg=np.median(image[ring])
    distance=max(65.,3.*noise)
    centered=np.clip(image.astype('float32')-bg,-distance,distance)
    sig=tuple(scale/float(s) for s in spacing)
    numerator=ndimage.gaussian_filter(centered*mask,sig,mode='constant')
    denominator=ndimage.gaussian_filter(mask.astype('float32'),sig,mode='constant')
    return np.divide(numerator,denominator,out=np.zeros_like(numerator),where=denominator>1.e-5)

def measurements(row,raw,base,organ,sxy):
    x,y,r=row['x'],row['y'],row['radius_mm']
    h=np.ceil((1.9*r+7.)/np.array(sxy)).astype(int)
    x0=max(0,int(x)-h[0]);y0=max(0,int(y)-h[1])
    xy=(slice(x0,min(raw.shape[0],int(x)+h[0]+1)),slice(y0,min(raw.shape[1],int(y)+h[1]+1)))
    i,j=np.ogrid[xy]
    d=np.hypot((i-x)*sxy[0],(j-y)*sxy[1])/r
    anatomical_ring=(d>=1.2)&(d<=1.9)
    taper=.5+.5*np.cos(np.pi*np.clip(2*d-1,0,1))
    taper[d>=1]=0
    layers=[]
    for dz in row['planes']:
        z=row['z']+dz
        t=xy+(z,)
        liver=organ[t]
        ring=anatomical_ring&liver
        allowed=ring.sum()>=12 and ring.sum()>=.4*anatomical_ring.sum()
        if not allowed:
            layers.append(None)
            continue
        sample=raw[t][ring].astype('float32')
        noise=max(8.,float(1.4826*np.median(np.abs(sample-np.median(sample)))))
        def bands(a):
            fine=gaussian_in_liver(a,liver,noise,ring,sxy,.7)
            coarse=gaussian_in_liver(a,liver,noise,ring,sxy,1.6)
            return (coarse,fine-coarse)
        layers.append((bands(raw[t]),bands(base[t]),noise))
    estimates={}
    for idx,dz in enumerate(row['planes']):
        z=row['z']+dz
        plane=layers[idx]
        vec=np.zeros(taper.shape,dtype='float32')
        if plane is not None:
            low,generated,noise=plane
            neighbours=[layers[k] for k in (idx-1,idx+1) if 0<=k<len(layers) and layers[k] is not None]
            for band,(measured,prior,cap,scale) in enumerate(zip(low,generated,(18.,7.),(.35,.2))):
                orientation=np.sign(measured)
                mag=np.abs(measured)
                if neighbours:
                    nearby=np.mean([p[0][band] for p in neighbours],axis=0)
                    agrees=nearby*orientation>0
                    retained=np.where(agrees,.7*mag+.3*np.minimum(mag,np.abs(nearby)),mag)
                    cross=np.clip((nearby*orientation)/max(4.,noise*scale),0,1)
                else:
                    retained=mag
                    cross=0.
                single=np.clip((mag/max(4.,noise*scale)-1.)*.5,0,1)
                evidence=np.maximum(cross,single)
                gap=retained-np.maximum(0.,prior*orientation)
                vec+=orientation*np.clip(gap,0,cap)*evidence
        vec=np.clip(vec,-20.,20.)*taper*organ[xy+(z,)]
        estimates[z]=(xy,vec.astype('float32'))
    return estimates

def on_crop(values,sl,shape):
    output=np.zeros(shape,'float32')
    for xy,field in values:
        start=[max(a.start,b.start) for a,b in zip(sl,xy)]
        end=[min(a.stop,b.stop) for a,b in zip(sl,xy)]
        if min(e-s for s,e in zip(start,end))<=0:continue
        dst=tuple(slice(b-c.start,e-c.start) for b,e,c in zip(start,end,sl))
        src=tuple(slice(b-c.start,e-c.start) for b,e,c in zip(start,end,xy))
        assert not np.any((output[dst]!=0)&(field[src]!=0))
        output[dst]+=field[src]
    return output

@torch.inference_mode()
def estimate(model,q,noise,baseline,old_weight,shift):
    """Old local kernel is identical to original; new constraint is in signed contrast/edge space."""
    measured=q[:,1:2]
    with torch.autocast(device_type=q.device.type,dtype=torch.float16,enabled=q.device.type=='cuda'):
        mean,context=model.cond(q)
        paired_m=torch.cat((mean,mean));paired_ctx=torch.cat((context,context))
        latent=torch.cat((noise,-noise))
        core=measured+50*mean
        def hu(clean):
            return core+25*(clean[:1]+clean[1:])*.5
        for i,level in enumerate(paired.strong.TIMES):
            a=torch.full((2,1,1,1),level,device=q.device)
            clean=model.pred(latent,paired_ctx,paired_m,a)
            if i>=len(paired.strong.TIMES)-2:
                gap=measured-hu(clean)
                old=gap.sign()*torch.minimum(.35*gap.abs(),torch.full_like(gap,8.))*old_weight
                strength=.5 if i==len(paired.strong.TIMES)-2 else 1.
                clean=clean+(strength/25.)*(old+shift)
            if i<len(paired.strong.TIMES)-1:
                following=paired.strong.TIMES[i+1]
                latent=following**.5*clean+(1-following)**.5*(latent-level**.5*clean)/(1-level)**.5
        candidate=hu(clean)
        gap=measured-baseline
        old_bound=torch.minimum(.35*gap.abs(),torch.full_like(gap,8.))*old_weight
        old_delta=gap.sign()*torch.minimum(((candidate-baseline)*gap.sign()).clamp_min(0),old_bound)
        new_delta=shift.sign()*torch.minimum(((candidate-baseline)*shift.sign()).clamp_min(0),shift.abs())
        return baseline+old_delta+new_delta

def choice_map(case,rows,arm):
    if arm=='old':return {r['id']:'old' for r in rows}
    if arm=='uniform':return {r['id']:'new' for r in rows}
    decisions=read(SELECTION)['cases'][case]
    out={r['id']+'@'+r['place']:r['action'] for r in decisions}
    assert set(out)=={r['id'] for r in rows} and set(out.values())<={'new','old','base'}
    return out

def same_file(case,arm,src,baseline,actions):
    path=H/f'{case}-{arm}.nii.gz'
    if not path.exists():path.symlink_to(src)
    assert os.path.samefile(path,src)
    arr=np.asarray(nib.load(src).dataobj)
    info=dict(case=case,arm=arm,storage='identity to equivalent whole-case condition',identity_source=str(src),output=str(path),output_sha256=paired.sha(path),baseline_path=str(V/f'{case}-baseline.nii.gz'),actions=sum(v!='base' for v in actions.values()),site_actions=actions,changed_voxels=int(np.count_nonzero(arr!=baseline)),max_abs_delta_hu=int(np.max(np.abs(arr.astype('int32')-baseline))),changed_voxels_outside_control_support=0)
    paired.save_json(H/f'{case}-{arm}-qc.json',info)

def run_case(case,rows,arm,dev):
    qpath=H/f'{case}-{arm}-qc.json'
    if qpath.exists():return
    ct,raw,organ,_,_=paired.read_files(case)
    basepath=V/f'{case}-baseline.nii.gz'
    base=np.asarray(nib.load(basepath).dataobj)
    actions=choice_map(case,rows,arm)
    if arm=='adaptive' and len(set(actions.values()))==1:
        k=next(iter(actions.values()))
        source={'old':H/f'{case}-old.nii.gz','base':basepath,'new':H/f'{case}-uniform.nii.gz'}[k]
        same_file(case,arm,source,base,actions)
        return
    net=paired.strong.load_for(case,dev)
    sxy=ct.header.get_zooms()[:2]
    new={r['id']:measurements(r,raw,base,organ,sxy) for r in rows if actions[r['id']]=='new'}
    old=[r for r in rows if actions[r['id']]=='old']
    zs=sorted({r['z']+dz for r in rows if actions[r['id']]!='base' for dz in r['planes']})
    volume=base.copy(order='F')
    bands=[]
    for z in zs:
        sl,mix=paired.derive_grid(raw,organ,z,sxy)
        q,noise,standard=paired.predict(raw,case,z,sl,net,dev)
        src=raw[sl+(z,)].astype('float32')
        b=base[sl+(z,)]
        assert np.array_equal(b,paired.quantize(src,mix,paired.tensor_slice(standard))),(case,z)
        taper=paired.weights_on_slice(old,z,sl,*sxy)['protect']
        field=on_crop([fields[z] for fields in new.values() if z in fields],sl,mix.shape)
        assert not ((taper>0)&(field!=0)).any()
        as_tensor=lambda a:torch.from_numpy(a[None,None]).to(dev)
        val=estimate(net,q,noise,standard,as_tensor(taper),as_tensor(field))
        current=paired.quantize(src,mix,paired.tensor_slice(val)).astype('int32')
        diff=current-b
        gap=src.astype('int32')-b
        old_cap=np.floor(taper*np.minimum(.35*np.abs(gap),8.))
        od=np.sign(gap)*np.clip(diff*np.sign(gap),0,old_cap)
        new_cap=np.floor(np.abs(field)*mix)
        nd=np.sign(field)*np.clip(diff*np.sign(field),0,new_cap)
        delta=(od+nd).astype('int16')
        assert np.max(np.abs(delta))<=20 and not delta[(taper==0)&(field==0)].any()
        volume[sl+(z,)]=b+delta
        bands.append(dict(z=z,same_seed_baseline_bitwise_equal=True,new_requested_field_voxels=int(np.count_nonzero(field)),new_field_absmax_hu=float(np.max(np.abs(field))),changed_voxels=int(np.count_nonzero(delta))))
    path=H/f'{case}-{arm}.nii.gz'
    paired.save_nifti(volume,ct,path)
    n=sum(r['changed_voxels'] for r in bands)
    assert n==np.count_nonzero(volume!=base)
    info=dict(case=case,arm=arm,storage='joint generated volume',output=str(path),output_sha256=paired.sha(path),baseline_path=str(basepath),baseline_sha256=paired.sha(basepath),actions=sum(v!='base' for v in actions.values()),site_actions=actions,uniform_rule_sha256=paired.sha(RULES),selection_sha256=paired.sha(SELECTION) if arm=='adaptive' else None,changed_voxels=n,max_abs_delta_hu=int(np.max(np.abs(volume.astype('int32')-base))),changed_voxels_outside_control_support=0,per_plane=bands,method_sha256=paired.sha(Path(__file__)),input_geometry_verified=True,old_uses_exact_v3_limits=True)
    paired.save_json(qpath,info)
    print('published',case,arm,n,flush=True)

def audit():
    cases=anchors(); rows_out=[]; qc_rows=[]
    for case,sites in cases.items():
        base=nib.load(V/f'{case}-baseline.nii.gz')
        baseline=np.asarray(base.dataobj) if sites else None
        sx,sy=base.header.get_zooms()[:2]
        xx,yy=np.ogrid[:base.shape[0],:base.shape[1]]
        for arm in ARMS:
            p=H/f'{case}-{arm}.nii.gz';record=read(H/f'{case}-{arm}-qc.json')
            out=nib.load(p)
            assert np.array_equal(out.affine,base.affine) and out.shape==base.shape and out.get_data_dtype()==base.get_data_dtype()==np.int16
            assert record['output_sha256']==paired.sha(p)
            qc_rows.append({k:record[k] for k in ('case','arm','output_sha256','changed_voxels','max_abs_delta_hu','storage')})
            if not sites:
                assert os.path.samefile(p,V/f'{case}-baseline.nii.gz')
                continue
            actions=choice_map(case,sites,arm)
            total=0
            dst=np.asarray(out.dataobj)
            coverage={}
            for s in sites:
                disc=np.hypot((xx-s['x'])*sx,(yy-s['y'])*sy)<s['radius_mm']
                vals=[]
                for dz in s['planes']:
                    z=s['z']+dz
                    if z not in coverage:coverage[z]=np.zeros(disc.shape,bool)
                    assert not np.any(coverage[z]&disc)
                    coverage[z]|=disc
                    vals.append(dst[:,:,z][disc].astype('int32')-baseline[:,:,z][disc])
                d=np.concatenate(vals);n=np.count_nonzero(d);total+=n
                cap={'old':8,'new':20,'base':0}[actions[s['id']]]
                assert np.max(np.abs(d))<=cap
                rows_out.append(dict(case=case,arm=arm,site=s['id'],action=actions[s['id']],changed_voxels=int(n),requested_voxels=len(d),max_abs_delta_hu=int(np.max(np.abs(d))),mean_abs_delta_hu=float(np.mean(np.abs(d)))))
            assert np.count_nonzero(dst!=baseline)==total==record['changed_voxels']
    with (H/'逐位置生成复核.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows_out[0]);w.writeheader();w.writerows(rows_out)
    paired.save_json(H/'summary.json',dict(arms=ARMS,cases=sorted(cases),records=qc_rows,geometry_compared=True,full_volume_checked=True,checksums={str(p):paired.sha(p) for p in (RULES,S,Path(__file__),H/'old.py',SELECTION,V/'method-and-folds.json')},pretrained_generator='same patient-held-out residual diffusion generator, same seed as V3',site_rows=len(rows_out),total_changed_per_arm={a:sum(r['changed_voxels'] for r in qc_rows if r['arm']==a) for a in ARMS}))

def main():
    parser=argparse.ArgumentParser();parser.add_argument('arm',choices=('uniform','adaptive','audit'))
    arm=parser.parse_args().arm
    if arm=='audit':audit();return
    dev=init()
    with (H/f'{arm}.lock').open('a+') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for case,rows in anchors().items():
            if rows:run_case(case,rows,arm,dev)

if __name__=='__main__':main()

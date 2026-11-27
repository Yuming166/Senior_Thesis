"""Apply the same geometry and display-to-HU reconstruction to both arms."""
import argparse
import hashlib
import json
import os
from pathlib import Path

import nibabel as nib
import numpy as np
from PIL import Image
from scipy import ndimage as nd

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
PROTOCOL = HERE/'protocol.json'
ARMS = ('direct', 'guided')
LOCK = '72d063d0d5469e2e4ba78fd7262bce40829f5a40da2373a79a5d97d2e858a5e0'
YY, XX = np.indices((512,512))


def sha(path):
    with open(path,'rb') as handle:
        return hashlib.file_digest(handle,'sha256').hexdigest()


def save_json(path, data):
    tmp = path.with_suffix('.partial')
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    tmp.replace(path)


def gradient(im):
    sm = nd.gaussian_filter(im.astype(np.float32),1.5)
    return np.stack(np.gradient(sm),axis=-1), sm


def body_mask(hu):
    body = nd.binary_fill_holes(nd.binary_closing(hu>-400.,iterations=3))
    lab,n = nd.label(body)
    count = np.bincount(lab.ravel()); count[0] = 0
    if not n or count.max()<1000:
        raise ValueError('no body identified')
    return lab == count.argmax()


def register(ref, mov, mask, size):
    """Return the offset in the moving image to sample at a fixed-image point."""
    y,x = np.nonzero(mask)
    f = ref[y,x]
    fnorm = float(np.sum(f*f,dtype=np.float64))
    if fnorm<=0:
        return 0,0,-1.
    best = None
    for dy in range(-size,size+1):
        for dx in range(-size,size+1):
            m = mov[y+dy,x+dx]
            mnorm = float(np.sum(m*m,dtype=np.float64))
            corr = float(np.sum(f*m,dtype=np.float64)/np.sqrt(max(1.e-20,fnorm*mnorm)))
            key = (corr,-(dx*dx+dy*dy),-abs(dy),-abs(dx))
            if best is None or key>best[0]:
                best=(key,dy,dx)
    return best[1],best[2],float(best[0][0])


def ncc(a,b):
    a=a.astype(np.float64); b=b.astype(np.float64)
    a-=a.mean(); b-=b.mean()
    denom=np.sqrt(np.sum(a*a)*np.sum(b*b))
    return float(np.clip(np.sum(a*b)/denom,-1.,1.)) if denom>0 else -1.


def shift_moving(image,dy,dx):
    ys=np.clip(np.arange(512)+dy,0,511)
    xs=np.clip(np.arange(512)+dx,0,511)
    return image[ys[:,None],xs[None,:]]


def inspect(source,hu,rgb,candidate):
    # Combining signed x/y gradient agreement makes edge orientation part of each match.
    candidate_dist2=(YY-candidate['y'])**2+(XX-candidate['x'])**2
    body=body_mask(hu)
    inner=body&(YY>=16)&(XX>=16)&(YY<496)&(XX<496)
    gr,sm=gradient(source)
    moving=np.asarray(Image.fromarray(rgb).convert('L'),dtype=np.float32)
    gm,_=gradient(moving)
    strength=(gr**2).sum(axis=2)
    anchors=inner&(strength>=max(float(np.percentile(strength[inner],65)),1.0))
    global_mask=anchors&(candidate_dist2>48**2)&(YY%2==0)&(XX%2==0)
    if global_mask.sum()<100:
        raise ValueError('too few body anchors')
    dy,dx,global_corr=register(gr,gm,global_mask,10)
    aligned=shift_moving(moving,dy,dx)
    color=shift_moving(rgb,dy,dx).astype(np.int16)
    g_aligned,sm_aligned=gradient(aligned)
    anchor_body=inner&(candidate_dist2>48**2)
    body_corr=ncc(sm[anchor_body],sm_aligned[anchor_body])
    soft=anchor_body&(hu>-15)&(hu<155)
    bias=float(np.median((sm_aligned-sm)[soft])*(180/255))
    chroma_p95=float(np.percentile((color.max(axis=-1)-color.min(axis=-1))[anchor_body],95))
    annulus=anchors&(candidate_dist2>=24**2)&(candidate_dist2<=60**2)
    ly,lx,lc=register(gr,g_aligned,annulus,5) if annulus.sum()>=100 else (0,0,None)
    patches=[]
    for cy in (64,160,256,352,448):
        for cx in (64,160,256,352,448):
            pmask=anchors&(candidate_dist2>48**2)&(XX>=cx-48)&(XX<cx+48)&(YY>=cy-48)&(YY<cy+48)
            if pmask.sum()<100: continue
            py,px,pc=register(gr,g_aligned,pmask,5)
            patches.append({'cy':cy,'cx':cx,'dy':py,'dx':px,'cosine':pc})
    displacement=float(np.percentile([np.hypot(p['dy'],p['dx']) for p in patches],90)) if patches else None
    checks={
        'whole_tile_translation':float(np.hypot(dx,dy))<=4.,
        'anchor_structure':global_corr>=.55, 'body_ncc':body_corr>=.90,
        'outside_target_tissue_bias':abs(bias)<=15.,'grayscale':chroma_p95<=10.,
        'candidate_neighborhood':lc is None or (np.hypot(ly,lx)<=3. and lc>=.40),
        'distributed_local_geometry':len(patches)>=4 and displacement is not None and displacement<=3.,
    }
    checks={k:bool(v) for k,v in checks.items()}
    edgeweight=np.clip(np.minimum(hu+20.,160.-hu)/5.,0.,1.)
    out=hu+edgeweight*(aligned-source)*(180./255.)
    if not np.all(np.isfinite(out)) or not np.array_equal(hu[edgeweight==0],out[edgeweight==0]):
        raise ValueError('outside-window HU preservation failed')
    return out, {
        'input_reference_yx': [512,512], 'moving_sample_dx_px':dx, 'moving_sample_dy_px':dy,
        'anchors_n':int(global_mask.sum()), 'global_gradient_cosine':global_corr, 'masked_body_ncc':body_corr,
        'median_soft_tissue_change_HU_equivalent_excluding_focus':bias,'body_chroma_p95':chroma_p95,
        'outside_focus_patch_displacement_p90_px':displacement,'candidate_annulus_n':int(annulus.sum()),
        'candidate_annulus_residual_dx':lx,'candidate_annulus_residual_dy':ly,'candidate_annulus_cosine':lc,
        'distributed_patches':patches,'checks':checks,'panel_pass':all(checks.values()),
    }


def process(arm,run_self_test=False):
    assert sha(PROTOCOL)==LOCK
    srcmeta=STUDY/'inputs/manifest.json'
    m=json.loads(srcmeta.read_text())
    image=Path(m['image']); rawpath=Path(m['source_nifti'])
    assert sha(image)==m['image_sha256'] and sha(rawpath)==m['source_sha256']
    editpath=image if run_self_test else STUDY/'outputs'/f'{arm}.png'
    if not editpath.is_file(): raise FileNotFoundError(editpath)
    with Image.open(editpath) as f:
        edited=f.convert('RGB')
    with Image.open(image) as f:
        r_im=f.convert('L')
    ni=nib.load(rawpath)
    v=np.asarray(ni.dataobj,dtype=np.float32).copy()
    qc={'arm':arm,'case':m['case'],'generated_raster':str(editpath),'edit_sha256':sha(editpath),
        'protocol_sha256':LOCK,'input_manifest_sha256':sha(srcmeta),'source_sha256':sha(rawpath),
        'canvas_wh':list(edited.size), 'panels':[]}
    qw,qh=edited.size
    qc['canvas_pass']=abs(qw/qh-1.)<=.01 and min(qw,qh)//2>=384
    for p in m['panels']:
        z=p['z_index']; orig=v[:,:,z].T.copy()
        want=np.rint(np.clip((orig+20.)/180.,0.,1.)*255.).astype('uint8')
        source=np.array(r_im.crop(tuple(p['bbox_xyxy'])))
        assert np.array_equal(want,source), 'montage and native HU differ'
        box=tuple(round(pos*(qw if i%2==0 else qh)/1024) for i,pos in enumerate(p['bbox_xyxy']))
        rgb=np.array(edited.crop(box).resize((512,512),Image.Resampling.LANCZOS))
        target,vals=inspect(source.astype(np.float32),orig,rgb,m['candidate'])
        qc['panels'].append(dict(index=p['index'],z=z,**vals))
        v[:,:,z]=target.T
        if run_self_test and not np.array_equal(orig,target):raise ValueError('identity display changed native HU')
    qc['arm_pass']=bool(qc['canvas_pass'] and all(p['panel_pass'] for p in qc['panels']))
    if run_self_test:
        if not qc['arm_pass']: raise ValueError('identity display did not pass quality gates')
        return qc
    path=HERE/arm
    ct=path/('ct' if qc['arm_pass'] else 'qc_failed_ct')
    ct.mkdir(parents=True,exist_ok=True)
    out=ct/f"{m['case']}.nii"
    head=ni.header.copy();head.set_data_dtype(np.float32)
    native=nib.Nifti1Image(v,ni.affine,head)
    for getter,setter in [(ni.get_qform,native.set_qform),(ni.get_sform,native.set_sform)]:
        aff,code=getter(coded=True);setter(aff,int(code))
    tmp=out.with_name(out.stem+'.tmp.nii')
    nib.save(native,tmp)
    saved=nib.load(tmp)
    assert np.array_equal(saved.affine,ni.affine) and saved.shape==ni.shape
    keep={p['z_index'] for p in m['panels']}
    for z in range(saved.shape[2]):
        if z not in keep:
            assert np.array_equal(np.asarray(saved.dataobj[:,:,z]),np.asarray(ni.dataobj[:,:,z]))
    tmp.replace(out)
    qc.update(volume=str(out),volume_sha256=sha(out),unchanged_plane_count=saved.shape[2]-len(keep))
    save_json(path/'qc.json',qc)
    if all((HERE/a/'qc.json').exists() for a in ARMS):
        arm_pass={a:json.loads((HERE/a/'qc.json').read_text())['arm_pass'] for a in ARMS}
        save_json(HERE/'pair_qc.json',{'arm_pass':arm_pass,'comparison_pass':all(arm_pass.values()),'protocol_sha256':LOCK})
    return qc


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('arm',choices=(*ARMS,'self-test'))
    args=parser.parse_args()
    q=process(args.arm,args.arm=='self-test')
    print(json.dumps({'arm':q['arm'],'pass':q['arm_pass'],'panel_ncc':[round(x['masked_body_ncc'],3) for x in q['panels']]}))
    if args.arm=='self-test':
        save_json(HERE/'identity_check.json',{'pass':q['arm_pass'],'native_HU_restored_exactly':True,'panels':len(q['panels']),'protocol_sha256':LOCK})


if __name__ == '__main__':
    main()

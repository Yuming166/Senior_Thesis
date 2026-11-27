"""Extend the frozen three-slice counterfactuals on the native axial grid."""
from pathlib import Path
import csv
import hashlib
import json
import nibabel as nib
import numpy as np

OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[1]
OLD=ROOT/'action-evidence-v2/data'
Z=np.array([-6.,-4.,-2.,0.,2.,4.,6.])
SUB=np.arange(-1.375,1.5,.25)

def phantom(sx,sy,rng):
    # Preserve the sampling order/operations from action-evidence-v2/data/prepare.py.
    xy=np.stack(np.meshgrid(np.arange(65)-32,np.arange(65)-32,indexing='ij'),axis=-1)*[sx,sy]
    gap=rng.uniform(5.8,11.2);theta=rng.uniform(-np.pi,np.pi)
    e=np.array([np.cos(theta),np.sin(theta)]);v=np.array([-e[1],e[0]])
    mid=rng.uniform(-2,2,size=2);mu=mid+np.array([-1,1])[:,None]*gap*e/2
    rad=rng.uniform(1.55,2.55,2)
    ratio=rng.uniform(.72,1.22,2)
    axes=rng.uniform(-np.pi,np.pi,2)
    amp0=rng.uniform(15,34);amp=amp0*rng.uniform(.78,1.16,2)
    rz=rng.uniform(2.35,4.6,2);z0=rng.uniform(-.65,.65,2)
    drift=rng.uniform(-.20,.20,(2,2))
    junction=rng.uniform(2.45,3.4);branch=rng.choice([-1,1])
    tangent=rng.uniform(-.8,.8)*e+rng.uniform(-.85,.85)*v
    splay=rng.uniform(.15,.55)
    def geometry(z):
        centers=mu+drift*z
        if abs(z)<=1.5:
            return centers,centers,1.
        depth=abs(z)-1.5
        if branch*z>0:
            u=min(1.,depth/(junction-1.5));u=u*u*(3.-2*u)
            anchor=mid+tangent*depth
            cc=(1-u)*centers+u*anchor
            spread=np.sqrt(1+u)
        else:
            cc=centers+tangent*.4*depth+np.array([-1,1])[:,None]*splay*depth*e
            spread=1.
        return centers,cc,spread
    def frame(z):
        centers,cc,spread=geometry(z)
        amp_z=amp*np.exp(-.5*((z-z0)/rz)**2)
        def profile(c,scale):
            parts=[]
            for h in range(2):
                dx,dy=np.moveaxis(xy-c[h],-1,0)
                a,b=np.cos(axes[h]),np.sin(axes[h])
                parts.append(amp_z[h]*np.exp(-.5*(((a*dx+b*dy)/(rad[h]*scale))**2+
                                                     ((-b*dx+a*dy)/(rad[h]*ratio[h]*scale))**2)))
            return np.maximum(*parts)
        nodule=profile(centers,1)
        if abs(z)<=1.5:return nodule,nodule
        vessel=profile(cc,spread);vessel*=nodule.sum()/vessel.sum()
        return nodule,vessel
    def pixels(z):
        nd,ve,_=geometry(z)
        return 32+np.stack([nd,ve])/np.array([sx,sy])
    sig=np.zeros((3,len(Z),65,65))
    tracks=np.full((3,len(Z),2,2),np.nan)
    subtracks=np.full((3,len(Z),len(SUB),2,2),np.nan)
    for j,zc in enumerate(Z):
        tracks[1:,j]=pixels(zc)
        for h,d in enumerate(SUB):
            n,y=frame(zc+d);sig[1,j]-=n/12;sig[2,j]-=y/12
            subtracks[1:,j,h]=pixels(zc+d)
    return sig.astype('float32'),tracks.astype('float32'),subtracks.astype('float32'),int(branch),float(branch*junction)

def store(filename, **kw):
    target=OUT/filename
    temp=target.with_name(target.stem+'.partial.npz')
    np.savez_compressed(temp,**kw);temp.replace(target)
    digest=hashlib.sha256(target.read_bytes()).hexdigest()
    (OUT/(target.stem+'.sha256')).write_text(f"{digest}  {target.name}\n")

def main():
    with np.load(OLD/'scenes.npz') as file:
        old=file['vols'];old_truth=file['xy_truth']
        meta={k:file[k] for k in ('case','site','sx','sy','conditions','x','y','k')}
    n=old.shape[0]; assert n==240
    vols=np.empty((n,3,7,65,65),'float32'); sigs=np.zeros_like(vols)
    ref=np.empty((n,3,5,65,65),'float32');tra=[];subtra=[];tags=[];joins=[]
    with (OLD/'位置与形态.csv').open(encoding='utf-8-sig') as f:metadata=list(csv.DictReader(f))
    RNG=np.random.default_rng(557121);source={}
    for i,site in enumerate(meta['site']):
        c=str(meta['case'][i]);sx=float(meta['sx'][i]);sy=float(meta['sy'][i])
        if c not in source:
            lowdir=ROOT/'detectors-v1/ct';routinedir=ROOT/'detectors-full-v1/ct'
            low=nib.load(lowdir/(c+'.nii'));hi=nib.load(routinedir/(c+'.nii'))
            assert low.shape==hi.shape and np.allclose(low.affine,hi.affine,atol=1e-4)
            assert np.allclose(low.header.get_zooms()[:3],[sx,sy,2.],atol=1.e-5)
            zz=np.array(json.loads((lowdir/(c+'.json')).read_text())['z_mm'])
            assert np.allclose(np.diff(zz),2.),(c,np.unique(np.diff(zz)))
            rr=np.array(json.loads((routinedir/(c+'.json')).read_text())['z_mm'])
            assert np.allclose(zz,rr)
            source[c]=low,hi
        low,hi=source[c]
        x,y,k=[int(meta[key][i]) for key in ('x','y','k')]
        assert k>=3 and k+3<low.shape[2]
        roi=(slice(x-32,x+33),slice(y-32,y+33),slice(k-3,k+4))
        clean=np.asarray(low.dataobj[roi],dtype='float32').transpose(2,0,1)
        routine=np.asarray(hi.dataobj[roi],dtype='float32').transpose(2,0,1)
        sig,tr,st,side,zmerge=phantom(sx,sy,RNG)
        sigs[i]=sig;tra.append(tr);subtra.append(st);tags.append(side);joins.append(zmerge)
        vols[i]=clean[None]+sig
        ref[i]=routine[None,1:-1]+sig[:,1:-1]
        np.testing.assert_array_equal(vols[i,:,2:5],old[i])
        np.testing.assert_array_equal(tr[1,3],old_truth[i])
        assert metadata[i]['site']==site and int(metadata[i]['分叉方向'])==side
    assert np.isfinite(vols).all() and np.isfinite(ref).all()
    previous=ROOT/'joint-volume-v1/data'
    with np.load(previous/'input.npz') as f:
        np.testing.assert_array_equal(f['vols'],vols[:,:,1:-1])
    with np.load(previous/'reference.npz') as f:
        np.testing.assert_array_equal(f['reference'],ref[:,:,1:-1])
        np.testing.assert_array_equal(f['signal'],sigs[:,:,1:-1])
        np.testing.assert_array_equal(f['tracks'],np.stack(tra)[:,:,1:-1])
        np.testing.assert_array_equal(f['thin_tracks'],np.stack(subtra)[:,:,1:-1])
        np.testing.assert_array_equal(f['junction_z_mm'],joins)
    join=np.array(joins)
    flank=np.where(join>0,5,1)
    distances=np.linalg.norm(np.stack(tra)[np.arange(n),2,flank,0]-np.stack(tra)[np.arange(n),2,flank,1],axis=1)
    assert np.all(distances<1.e-5) and np.all(np.abs(join)<4)
    print(f'All 240 geometrical mergers inside five output centers. Range {np.abs(join).min():.4f}–{np.abs(join).max():.4f} mm. Old 5 measured planes and labels pixel-exact.',flush=True)
    common={k:meta[k] for k in ('case','site','sx','sy','conditions')}
    store('input.npz',**common,vols=vols,z_offset_mm=Z)
    store('reference.npz',**common,signal=sigs,reference=ref,tracks=np.stack(tra),
          thin_tracks=np.stack(subtra),xy_truth=old_truth,branch_side=tags,junction_z_mm=joins,
          z_offset_mm=Z,output_z_mm=Z[1:-1],thin_offset_mm=SUB,
          voxel_ijk=np.stack([meta[k] for k in ('x','y','k')],axis=1))
    print('Bitwise exact reproduction of 240x3x3 archived planes and all 240 pairs of point labels.',flush=True)
if __name__=='__main__':main()

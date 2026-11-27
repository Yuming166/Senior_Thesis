"""Read generated 3-layer volumes, independently localize a pair and describe its anatomy."""
import argparse
import csv
import sys
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter, maximum_filter
HERE=Path(__file__).resolve().parent
BASE=HERE.parent
sys.path.insert(0,str(BASE.parent/'feedback-evidence-v1/pilot'))
from pilot import maps,features

def origin():
    with np.load(BASE/'data/input.npz') as f:
        return f['case'],f['site'],np.c_[f['sx'],f['sy']]

def responses(im,sp):
    zero=im-im.mean(axis=(1,2),keepdims=True)
    channels=[]
    for r in (1.3,2.4):
        sig=(0,r/sp[0],r/sp[1])
        channels.append(r*r*(gaussian_filter(zero,sig,order=(0,2,0))/sp[0]**2+
                         gaussian_filter(zero,sig,order=(0,0,2))/sp[1]**2))
    return np.maximum(*channels)

def localize(r,sp):
    x,y=np.ogrid[:65,:65]
    mask=np.hypot((x-32)*sp[0],(y-32)*sp[1])<=12
    p=np.argwhere(mask&(r>1.e-6)&(r>=maximum_filter(r,size=3)))
    if len(p)<2:return None
    i,j=np.triu_indices(len(p),k=1)
    separation=np.linalg.norm((p[i]-p[j])*sp,axis=1)
    ok=(separation>=3.4)&(separation<=16.)
    if not ok.any():return None
    i,j=i[ok],j[ok]; ph=r[tuple(p.T)]
    mi=np.minimum(ph[i],ph[j]);mx=np.maximum(ph[i],ph[j])
    best=np.lexsort((j,i,-mx,-mi))[0]
    return p[[i[best],j[best]]],mi[best]

def track(m,pair,sp):
    grid=np.indices((65,65))
    peaks=[];vals=[]
    for loc in pair:
        xy=(grid-loc[:,None,None])*sp[:,None,None]
        d2=(xy*xy).sum(axis=0)
        valid=d2<=2.5**2
        local=m[:,valid]
        # Soft endpoint coordinates per plane, in mm offset from central guess.
        weights=np.exp(np.clip((local-local.max(axis=1,keepdims=True))/4.-d2[valid]/4.5,-80,0))
        weights/=weights.sum(axis=1,keepdims=True)
        peaks.append(loc[None]*sp+weights@xy[:,valid].T)
        vals.append((weights*local).sum(axis=1))
    length=np.linalg.norm(peaks[0]-peaks[1],axis=1)
    weak=np.minimum(vals[0],vals[1]);edge=np.array([0,2])
    return np.array([length[1]-length[edge].min(),length[edge].max()-length[1],abs(length[0]-length[2]),
            weak[1]-weak[edge].mean(),weak[edge].min()])

def readers(image,sp):
    im=image.astype('float32')
    log=responses(im,sp); ms=maps(im,sp)
    for kind,resp,nfeat in [('center',log[1],11),('volume',.5*log[1]+.25*(log[0]+log[2]),33)]:
        found=localize(resp,sp)
        if found is None:
            yield np.full((2,2),-1),np.zeros(nfeat)
            continue
        pq,score=found
        c,z,h=features(ms,*pq,sp)
        xf=np.r_[c,score] if kind=='center' else np.r_[c,z,h,track(ms[0],pq,sp),score]
        assert xf.size==nfeat
        yield pq,xf

def load_volume(seed,mode):
    if mode in ('raw','linear'):
        with np.load(BASE/'data/input.npz') as f:v=f['vols']
        return v[:,:,1:4] if mode=='raw' else .25*(v[:,:,:3]+v[:,:,2:])+.5*v[:,:,1:4]
    if mode=='template':
        with np.load(BASE/'data/reference.npz') as f:return f['signal'][:,:,1:4]
    return np.load(BASE/'render'/seed/(mode+'.npy'),mmap_mode='r')

def cache_path(seed,mode):
    return HERE/('obs_'+('fixed' if mode in ('raw','linear','template') else seed)+'_'+mode+'.npz')

def collect(seed,mode):
    dest=cache_path(seed,mode)
    if dest.exists():return
    cs,site,spacing=origin();vol=load_volume(seed,mode); n=len(cs)
    coords=np.empty((n,3,2,2,2),int);XX=[np.empty((n,3,k)) for k in (11,33)]
    for i in range(n):
        for t in range(3):
            for g,(xy,x) in enumerate(readers(vol[i,t],spacing[i])):
                coords[i,t,g]=xy; XX[g][i,t]=x
    tmp=dest.with_name(dest.stem+'.partial.npz')
    np.savez_compressed(tmp,coords=coords,center=XX[0],volume=XX[1],sites=site)
    tmp.replace(dest)
    print('Ready',seed,mode,flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('seed');ap.add_argument('modes',nargs='+')
    args=ap.parse_args()
    for mode in args.modes:collect(args.seed,mode)

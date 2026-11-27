"""A bounded local diffusion guide from measured, aligned bandpass evidence."""
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates

GRID=np.mgrid[:65,:65].astype('float32')

def band(x,sp):
    def smooth(s):
        return gaussian_filter(x,(0,s/sp[0],s/sp[1]),mode='reflect')
    return smooth(1.4)-smooth(4.)

def tapered(d,sigma,inner,outer):
    return np.exp(-0.5*(d/sigma)**2)*(.5+.5*np.cos(np.pi*np.clip((d-inner)/(outer-inner),0,1)))

def centroid(im, p, sp):
    xy=(GRID-p[:,None,None])*sp[:,None,None]
    d2=(xy*xy).sum(0)
    w=np.exp(-d2/4.5+np.clip(-im/4.,-4,4))*(d2<=6.25)
    return (xy*w).sum((1,2))/max(float(w.sum()),1e-6)

def points(im,pt):
    return map_coordinates(im,pt.T,order=1,mode='nearest',prefilter=False)

def track_field(plane,center,pp,sp,dist2):
    shifts=np.stack([centroid(plane,p,sp)-centroid(center,p,sp) for p in pp])
    shifts/=np.maximum(1,np.linalg.norm(shifts,axis=1,keepdims=True)/2.)
    # Numerically stable normalized weights; both become unimportant past compact support.
    w=np.exp(-(dist2-np.min(dist2,axis=0))/(2*3.5**2))
    shift=np.einsum('ka,kxy->axy',shifts/sp,w)/w.sum(0)
    sample=map_coordinates(plane,GRID+shift,order=1,mode='nearest',prefilter=False)
    return sample,shifts

def bridge_contrast(plane, pp, norm, sp):
    pts=pp[0]+np.array([.3,.5,.7])[:,None]*(pp[1]-pp[0])
    offset=2.5*norm/sp
    return float(.5*(points(plane,pts+offset)+points(plane,pts-offset)).mean()-points(plane,pts).mean())

def make_guide(bg, pp, spacing):
    if np.any(pp<0):
        return np.zeros((2,65,65),'float32'),(0.,0.)
    sp=np.array(spacing)
    pp=pp.astype('float64')
    C=bg[1]; v=pp[1]-pp[0]; vmm=v*sp
    gap=np.linalg.norm(vmm); unit=vmm/max(gap,1e-6)
    normal=np.array([-unit[1],unit[0]])
    dp=(GRID[None]-pp[:,:,None,None])*sp[None,:,None,None]
    d2=(dp**2).sum(1)
    ds=tapered(np.sqrt(d2.min(0)),2.7,4,7)
    t=np.clip(np.einsum('axy,a->xy',dp[0],unit)/max(gap,1e-6),.3,.7)
    dm=np.linalg.norm(dp[0]-vmm[:,None,None]*t,axis=0)
    bridge_win=tapered(dm,1.8,3,5)
    bridge0=bridge_contrast(C,pp,normal,sp)
    aligned=[]; bridges=[]; norms=[]
    for plane in (bg[0],bg[2]):
        am,shifts=track_field(plane,C,pp,sp,d2)
        aligned.append(am); norms.extend(np.linalg.norm(shifts,axis=1))
        conv=gap-np.linalg.norm(vmm+shifts[1]-shifts[0])
        evidence=bridge_contrast(plane,pp+shifts/sp,normal,sp)
        bridges.append(np.clip(conv/1.5,0,1)*np.clip(min(bridge0,evidence)/4,0,1))
    b=max(bridges)
    # A continuous-bridge read shifts relative emphasis from two separate endpoints.
    window=np.maximum((1-.65*b)*ds,b*bridge_win)
    sg=np.sign(C); mag=np.abs(C)
    npos=[np.maximum(0,sg*a) for a in aligned]
    target=sg*np.minimum(mag,np.median(np.stack([mag,*npos]),axis=0))
    conf=(np.clip(mag/4,0,1)*np.clip((npos[0]+npos[1])/8,0,1))
    # Require explicit agreement with at least one neighbor; when the target is zero, leave unchanged.
    weight=window*conf*(np.abs(target)>0)
    return np.stack([target,weight]).astype('float32'),(float(b),float(max(norms)))

def correction(tg,w,estimate,sp):
    d=np.clip(.65*(tg-band(estimate,sp)),-6,6)*w
    plus=np.maximum(d,0); minus=np.maximum(-d,0)
    ps=plus.sum((1,2),keepdims=True); ms=minus.sum((1,2),keepdims=True)
    small=np.minimum(ps,ms)
    return plus*(small/np.maximum(ps,1.e-9))-minus*(small/np.maximum(ms,1.e-9))

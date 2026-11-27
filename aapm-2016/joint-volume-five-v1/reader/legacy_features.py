"""Unmodified pure image functions from the preceding three-plane reader. The original modules also open simulation files at import."""

import numpy as np

from scipy.ndimage import gaussian_filter, map_coordinates, maximum_filter

# feedback-evidence-v1/pilot/pilot.py

def maps(vol, spacing):
    def gf(s, order=(0,0,0)):
        return gaussian_filter(vol,(0, s/spacing[0], s/spacing[1]),order=order)
    inner = gf(1.5)
    residual = vol-inner
    # Positive response means darker than the local background.
    return [
        gf(4.5)-inner,
        np.sqrt(np.maximum(4,gaussian_filter(residual**2,(0,4.5/spacing[0],4.5/spacing[1])))),
        gf(1.5,(0,2,0))/spacing[0]**2,
        gf(1.5,(0,1,1))/(spacing[0]*spacing[1]),
        gf(1.5,(0,0,2))/spacing[1]**2,
    ]

def features(m, p, q, spacing):
    delta=(q-p)*spacing
    length=np.linalg.norm(delta)
    u=delta/max(length,1e-6)
    v=np.array([-u[1],u[0]])
    mid=(p+q)/2
    # Sample relative to the two predicted peaks, in mm. Symmetric across endpoint order and z.
    locations=[(t,lateral) for t,lateral in [
        (-1,0),(1,0),(-.5,0),(.5,0),(0,0),(0,-3),(0,3),(-.5,-3),(-.5,3),(.5,-3),(.5,3)]]
    pts=np.array([mid+(u*t*length/2+v*y)/spacing for t,y in locations])
    select=lambda x: np.stack([map_coordinates(a,pts.T,order=1,mode='nearest') for a in x])
    val,noise,hxx,hxy,hyy=map(select,m)
    ev_gap=np.sqrt(.25*(hxx-hyy)**2+hxy**2)
    small=(hxx+hyy)/2-ev_gap
    large=(hxx+hyy)/2+ev_gap
    roundness=np.clip(small/(np.abs(large)+.5),-1,1)
    ends=val[:,:2]
    weak=ends.min(axis=1)
    mean=ends.mean(axis=1)
    balance=np.abs(ends[:,0]-ends[:,1])
    snr=(ends/noise[:,:2]).min(axis=1)
    round_min=roundness[:,:2].min(axis=1)
    bridge=val[:,4]-val[:,5:7].mean(axis=1)
    inner=val[:,2:4].mean(axis=1)-val[:,7:11].mean(axis=1)
    drift=val[:,2:4].mean(axis=1)-mean
    # Cross-sectional curvature along and normal to proposed bridge at midpoint.
    normal=v[0]**2*hxx[:,4]+2*v[0]*v[1]*hxy[:,4]+v[1]**2*hyy[:,4]
    parallel=u[0]**2*hxx[:,4]+2*u[0]*u[1]*hxy[:,4]+u[1]**2*hyy[:,4]
    ridge=normal-parallel
    center=[length,weak[1],mean[1],balance[1],snr[1],round_min[1],bridge[1],inner[1],drift[1],ridge[1]]
    n=np.array([0,2])
    neighbor=[weak[n].max(),weak[n].min(),np.mean(mean[n]),np.max(balance[n]),snr[n].max(),np.mean(round_min[n]),
              bridge[n].max(),bridge[n].min(),inner[n].max(),drift[n].max(),drift[n].min(),ridge[n].max()]
    cross=[mean[1]-np.mean(mean[n]),abs(weak[1]-np.max(weak[n])),max(bridge[n])-bridge[1],max(drift[n])-drift[1],round_min[1]-np.mean(round_min[n])]
    return np.array(center),np.array(neighbor),np.array(cross)

# joint-volume-v1/reader/extract.py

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

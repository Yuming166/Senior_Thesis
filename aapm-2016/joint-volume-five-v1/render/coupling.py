"""Directed edges between neighboring diffusion estimates, prepared entirely from measured data."""
from pathlib import Path
import sys
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates
BASE=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(BASE/'action-3d-v1/render'))
import guide

def bp(v,sp,lo,hi):
    return gaussian_filter(v,(0,lo/sp[0],lo/sp[1]))-gaussian_filter(v,(0,hi/sp[0],hi/sp[1]))

def tracked_centers(raw,pair,sp):
    pts=np.empty((len(raw),2,2))
    for z in range(len(raw)):
        for k,p in enumerate(pair):
            shift=guide.centroid(raw[z],p,sp)-guide.centroid(raw[len(raw)//2],p,sp)
            shift/=max(1,np.linalg.norm(shift)/2)
            pts[z,k]=p+shift/sp
    return pts

def interp(a,xy):
    return map_coordinates(a,xy,order=1,mode='nearest',prefilter=False)

def balanced(correction):
    plus=np.maximum(correction,0)
    minus=np.maximum(-correction,0)
    p=plus.sum(axis=(-2,-1),keepdims=True)
    n=minus.sum(axis=(-2,-1),keepdims=True)
    common=np.minimum(p,n)
    return plus*(common/np.maximum(1.e-8,p))-minus*(common/np.maximum(1.e-8,n))

def make_edges(evidence,actual_bp,coordinates,sp):
    fine=guide.band(evidence,sp)
    coarse=bp(evidence,sp,2.1,5.5)
    edges=[]
    for z,j in [(z,j) for z in range(len(evidence)) for j in (z-1,z+1) if 0<=j<len(evidence)]:
        pts=coordinates[z]
        delta=np.stack([guide.centroid(fine[j],p,sp)-guide.centroid(fine[z],p,sp) for p in pts])
        delta/=np.maximum(1,np.linalg.norm(delta,axis=1,keepdims=True)/2)
        d2=(((guide.GRID[None]-pts[:,:,None,None])*sp[None,:,None,None])**2).sum(axis=1)
        m=np.exp(-(d2-d2.min(axis=0))/(2*3.5**2))
        warp=(guide.GRID+np.einsum('ka,kxy->axy',delta/sp,m)/m.sum(axis=0)).astype('float32')
        neigh=interp(fine[j],warp)
        df=fine[z]-neigh
        dc=coarse[z]-interp(coarse[j],warp)
        consistent=df*dc>0
        weak=(np.abs(df)<2)&(np.abs(dc)<2)&(fine[z]*neigh>0)
        strength=np.minimum(np.abs(df),np.abs(dc))*consistent
        supported=np.minimum(abs(fine[z]),abs(neigh))*(fine[z]*neigh>0)
        target=np.where(weak,0.,np.sign(df)*np.minimum.reduce([abs(df),1.5*abs(dc),np.full_like(df,12)]))
        conf=np.clip(np.maximum(strength,supported)/5.,0,1)*(consistent|weak)
        mask=np.clip(np.abs(actual_bp[z])/4,0,1)*guide.tapered(np.sqrt(d2.min(axis=0)),4.,4.,8.)
        edges.append((z,j,warp,target.astype('float32'),(conf*mask).astype('float32')))
    return edges

def coupling(raw_prediction,sp,edges):
    current=guide.band(raw_prediction,sp)
    shifts=np.zeros_like(current)
    counts=np.zeros(len(current))
    for z,j,warp,target,weight in edges:
        current_diff=current[z]-interp(current[j],warp)
        shifts[z]+=np.clip(.55*(target-current_diff),-4,4)*weight
        counts[z]+=1
    return balanced(shifts/counts[:,None,None]).astype('float32')

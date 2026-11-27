from pathlib import Path
import sys, os, math, csv, zlib,time
import numpy as np
from scipy.ndimage import gaussian_filter as gf,maximum_filter as mf
from scipy.spatial.distance import pdist
import torch
r=Path(__file__).resolve().parent; base=r.parents[1]
bg=np.load(base/'feedback-pilot-v1/bg.npz')
types=['uninserted','one','two','y_dark','y_bright']; arms=['raw','fixed','first','random','best','feedback','sham']
klist=[1,2,4];sz=65;g0=np.arange(sz)-32;ix,iy=np.meshgrid(g0,g0,indexing='ij');px,py=ix+32,iy+32
def dump(path,rows):
 with path.with_suffix('.partial').open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
 path.with_suffix('.partial').replace(path)
def synthsignals(site,sx,sy,i):
 rng=np.random.default_rng(zlib.crc32(site.encode())); gap=[6,9,12][i%3];amp=[24,36][(i//3)%2]
 theta=rng.uniform(0,2*np.pi); u=np.array([np.cos(theta),np.sin(theta)]);v=np.array([-u[1],u[0]])
 c=rng.uniform(-2,2,size=2); sig1,sig2=rng.uniform(1.7,2.1,size=2)
 # z positions vary across upper/lower foci; counterbalance left/right.
 z0=.6 if rng.uniform()<.5 else -.6
 xx,yy=ix*sx-c[0],iy*sy-c[1]
 p1=c+u*gap/2;p2=c-u*gap/2
 def ctr(p):return (32+p[0]/sx,32+p[1]/sy)
 pts=np.array([ctr(p1),ctr(p2)])
 U=u[0]*xx+u[1]*yy;V=v[0]*xx+v[1]*yy
 def line(z,a,b):
  a,b=np.array(a),np.array(b);t=b-a
  n=np.clip(((U-a[0])*t[0]+(V-a[1])*t[1]+(z-a[2])*t[2])/(t@t),0,1)
  return (U-a[0]-n*t[0])**2+(V-a[1]-n*t[1])**2+(z-a[2]-n*t[2])**2
 joint=(0.,-1.5,-4.4)
 def render(z):
  f1=np.exp(-.5*(((U-gap/2)/sig1)**2+(V/(.9*sig1))**2+((z-z0)/(1.15*sig1))**2))
  f2=np.exp(-.5*(((U+gap/2)/sig2)**2+(V/(.9*sig2))**2+((z+z0)/(1.15*sig2))**2))
  ds=[line(z,(-1,-3.5,-13),joint)]
  for sg in [-1,1]:
   p=(sg*gap/2,0,0);end=(sg*gap/2+sg*1.25,1.75,8)
   ds.extend([line(z,joint,p),line(z,p,end)])
  vessel=np.exp(-.5*np.min(ds,axis=0)/(1.85**2))
  return np.stack([np.zeros_like(f1),f1,np.maximum(f1,f2),vessel,-vessel])
 sig=np.stack([np.mean([render(z+off) for off in [-1,0,1]],axis=0) for z in [-2,0,2]],axis=1).astype(np.float32)*-amp
 return sig,pts,gap,amp
def filt(a,s,sx,sy):return gf(a,(0,s/sx,s/sy),mode='reflect')
def extract_pairs(resp,mask,sx,sy,minmm=3.4):
 # Independently compute actual local maxima (no forced peaks on a shoulder).
 out=[]
 rad=1.65
 offsets=(np.hypot(ix*sx,iy*sy)<=rad)
 footprint=offsets[32-int(rad/sx)-1:34+int(rad/sx),32-int(rad/sy)-1:34+int(rad/sy)]
 # symmetric fallback via explicit radii
 rx,ry=math.ceil(rad/sx),math.ceil(rad/sy)
 footprint=offsets[32-rx:33+rx,32-ry:33+ry]
 peak=(resp>=mf(resp,footprint=footprint[None],mode='nearest')-1e-6)&mask
 for a,pm in zip(resp,peak):
  pts=np.argwhere(pm)
  order=np.argsort(-a[pts[:,0],pts[:,1]]) if len(pts) else []
  if len(pts)<1:out.append((-100.,np.array([32,32]),np.array([32,32])));continue
  best=np.empty(0);keys=[]
  for ia in order[:22]:
   p=pts[ia]; valid=[ib for ib in order[:22] if minmm<=np.linalg.norm((p-pts[ib])*[sx,sy])<=16]
   if valid: 
    q=pts[valid[0]];val=min(a[tuple(p)],a[tuple(q)])
    keys.append((float(val),p,q));break
  if keys:out.append(keys[0])
  else:
   p=pts[order[0]];out.append((-100.,p,p))
 return np.array([a[0] for a in out]),np.array([a[1] for a in out]),np.array([a[2] for a in out])
def review(im,raw,sx,sy,mask):
 dog=filt(im,1.15,sx,sy)*-1+filt(im,3.6,sx,sy)
 score,p,q=extract_pairs(dog,mask,sx,sy)
 n=np.arange(len(p));mid=np.rint((p+q)/2).astype(int)
 # Weakest peak unless a central bridge remains supported in adjacent planes.
 d=[]
 for s in [0,2]:
  rawdog=-filt(raw[:,s],1.25,sx,sy)+filt(raw[:,s],4,sx,sy)
  peakmin=np.minimum(rawdog[n,p[:,0],p[:,1]],rawdog[n,q[:,0],q[:,1]])
  d.append(rawdog[n,mid[:,0],mid[:,1]]>.45*np.maximum(peakmin,0))
 isbridge=(np.stack(d).sum(0)==2)
 where=np.where(isbridge[:,None],mid,q)
 return score,where,isbridge
def judge(im,sx,sy,mask):
 s=1.55;sig=(0,s/sx,s/sy)
 dxx=gf(im,sig,order=(0,2,0))/sx**2
 dyy=gf(im,sig,order=(0,0,2))/sy**2
 dxy=gf(im,sig,order=(0,1,1))/(sx*sy)
 tr=.5*(dxx+dyy);d=np.sqrt((.5*(dxx-dyy))**2+dxy**2)
 # Mutual positive convexity and local contrast, detects hypodense nodules.
 curvature=np.maximum(tr-d,0)*s*s
 ring=filt(im,4.5,sx,sy)-filt(im,1.55,sx,sy)
 resp=.60*curvature+.40*ring
 return extract_pairs(resp,mask,sx,sy)
def genrun():
 sys.path.insert(0,str(r.parent/'model'));import strong
 device=os.getenv('TOPO_DEVICE','cuda:0' if torch.cuda.is_available() else 'cpu');torch.set_num_threads(3)
 if 'cuda' in device:torch.cuda.set_per_process_memory_fraction(.095)
 for case in sorted(set(bg['case'])):
  folder=r/'by_case';folder.mkdir(exist_ok=True);fp=folder/(case+'.csv');tf=folder/(case+'_transfer.csv');lm=folder/(case+'_plans.csv')
  if fp.exists() and tf.exists() and lm.exists():continue
  tick=time.monotonic()
  model=strong.load_for(case,device);rows=[];transfer=[];plans=[]
  ids=np.flatnonzero(bg['case']==case)
  for nsite,i in enumerate(ids):
   site=str(bg['site'][i]);sx,sy=map(float,[bg['sx'][i],bg['sy'][i]])
   S,pts,gap,amp=synthsignals(site,sx,sy,nsite);clean=bg['q'][i]
   V=clean[None]+S; a=torch.from_numpy(V).to(device)
   mask=np.hypot(ix*sx,iy*sy)<=12; xx=pts[:,0];yy=pts[:,1]
   seed=zlib.crc32((site+'8818').encode());rg=np.random.default_rng(seed)
   ns=[torch.tensor(rg.standard_normal((1,1,65,65)).astype(np.float32),device=device).expand(5,-1,-1,-1) for _ in range(4)]
   def gen(seed,center=None):
    with torch.inference_mode():
     result=strong.synth(model,a,seed,center=center)
     return result[:,0].float().cpu().numpy()
   neutral=[gen(t) for t in ns];rnd=rg.integers(4)
   scores=[review(v,V,sx,sy,mask)[0] for v in neutral]
   n=np.arange(5);di=np.argmax(scores,axis=0)
   versions={'raw':V[:,1],'fixed':.25*V[:,0]+.5*V[:,1]+.25*V[:,2],'first':neutral[0],'random':neutral[rnd],'best':np.stack(neutral)[di,n]}
   for mode in ['feedback','sham']:
    result=neutral[0].copy()
    for k in [1,2,3]:
     score,pos,bridge=review(result,V,sx,sy,mask)
     center=(64-pos) if mode=='sham' else pos
     radius=np.sqrt(((px[None]-center[:,0,None,None])*sx)**2+((py[None]-center[:,1,None,None])*sy)**2)
     W=torch.tensor(.3*np.exp(-.5*(radius/3.5)**2),dtype=torch.float32,device=device)[:,None]
     proposal=gen(ns[k],W);newscore=review(proposal,V,sx,sy,mask)[0];better=newscore>score
     plans.extend(dict(case=case,site=site,scenario=types[j],strategy=mode,k=k+1,anchor_x=int(pos[j,0]),anchor_y=int(pos[j,1]),actual_x=int(center[j,0]),actual_y=int(center[j,1]),bridge=int(bridge[j]),offset_mm=round(np.linalg.norm((center[j]-pos[j])*[sx,sy]),4),accepted=int(better[j])) for j in range(5))
     result=np.where(better[:,None,None],proposal,result)
    versions[mode]=result
   for mode,y in versions.items():
    js,p,q=judge(y,sx,sy,mask)
    for j,t in enumerate(types):
     pos=np.array([p[j],q[j]]); ds=np.linalg.norm((pos[:,None,:]-pts[None,:,:])*[sx,sy],axis=-1)
     err=min(max(ds[0,0],ds[1,1]),max(ds[0,1],ds[1,0]))
     rows.append(dict(case=case,site=site,separation_mm=gap,contrast_hu=amp,scenario=t,strategy=mode,score=round(float(js[j]),5),assign_error_mm=round(float(err),5),found=int(js[j]>-99 and err<=3.5),p1x=p[j,0],p1y=p[j,1],p2x=q[j,0],p2y=q[j,1],firstx=round(pts[0,0],4),firsty=round(pts[0,1],4),secondx=round(pts[1,0],4),secondy=round(pts[1,1],4)))
     if j:
      s=S[j,1];delta=y[j]-y[0]
      transfer.append(dict(case=case,site=site,separation_mm=gap,contrast_hu=amp,scenario=t,strategy=mode,gain=float(np.sum(delta*s)/np.sum(s*s)),response_rmse_hu=float(np.sqrt(np.mean((delta[mask]-s[mask])**2)))))
  dump(tf,transfer);dump(lm,plans);dump(fp,rows);print(case,len(rows),round(time.monotonic()-tick,1),flush=True)
if __name__=='__main__':genrun()

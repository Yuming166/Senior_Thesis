import sys,csv,json,zlib,time
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter
import torch
r=Path(__file__).resolve().parent;old=r.parent/'three-slice-study-v1'
sys.path.insert(0,str(old/'code'));import diffusion as d
dev=torch.device('cpu');torch.set_num_threads(4)
ampseq=(0,6,12); strategies=('raw','first','random','best','gated','feedback','sham')
def blur(x,s,sx,sy):
 return gaussian_filter(x,(0,s/sx,s/sy),mode='reflect')
def chans(x,sx,sy):
 return np.stack([blur(x,s,sx,sy) for s in [1.25,2.5,4.5,7.5,11]],axis=-1)
def feature(x,sx,sy):
 return np.diff(chans(x,sx,sy),axis=-1)
def dog(x,sx,sy):
 return blur(x,4.5,sx,sy)-blur(x,1.7,sx,sy)
def peak(v,mask):
 ii,jj=np.nonzero(mask); order=v[:,ii,jj].argmax(axis=1); n=np.arange(len(v))
 return np.stack([ii[order],jj[order]],axis=1),v[n,ii[order],jj[order]]
def update(old,new,take):
 return np.where(take.reshape((-1,)+(1,)*(old.ndim-1)),new,old)
def save(p,rows):
 tmp=p.with_suffix('.partial')
 with tmp.open('w',newline='',encoding='utf8') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 tmp.replace(p)
def main():
 bg=np.load(r/'bg.npz');cases=bg['case'].astype(str);sites=bg['site'].astype(str);q=bg['q'];assert q.shape[1:]==(3,65,65);gr=np.arange(65)-32;xx,yy=np.meshgrid(gr,gr,indexing='ij')
 rng=np.random.default_rng(20261120)
 cals={};offs=np.empty((len(q),2),int);noises={};weights={};review_rows=[];transfer=[];diversity=[]
 for c in np.unique(cases):
  idx=np.where(cases==c)[0];sx,sy=[float(bg[key][idx[0]]) for key in ['sx','sy']]
  rr=np.hypot(xx*sx,yy*sy);choice=np.array(np.where((rr<=6)&(abs(xx*sx)<=6)&(abs(yy*sy)<=6))).T
  # circumscribed uniform draw is described in note; all true locations inside searched ROI.
  possible=np.array(np.where((abs(xx*sx)<=6)&(abs(yy*sy)<=6))).T
  offs[idx]=possible[rng.integers(len(possible),size=len(idx))]
  feats=feature(q[idx,1],sx,sy); cals[c]=feats[:,rr<=9].reshape(-1,4)
  # Unit negative signal known to judge, covariance from *other* patients only.
  t=(-np.exp(-.5*(rr/2.8)**2)).astype('float32');weights[c]=feature(t[None],sx,sy)[0,32,32]
 for c in np.unique(cases):
  X=np.concatenate([x for ct,x in cals.items() if ct!=c]);cov=np.cov(X,rowvar=False);cov+=.01*np.trace(cov)/4*np.eye(4)
  w=np.linalg.solve(cov,weights[c]);weights[c]=(w/np.sqrt(w@cov@w)).astype('float32')
 for c in np.unique(cases):
  start=time.monotonic();ci=d.cases.index(c);ck=torch.load(d.models/f'fold{1-ci%2}.pt',map_location='cpu',weights_only=True);assert c not in ck['train']
  net=d.Net();net.load_state_dict(ck['weights']);net=net.eval().to(dev,memory_format=torch.channels_last)
  ids=np.where(cases==c)[0];sx,sy=[float(bg[k][ids[0]]) for k in ['sx','sy']];mask=np.hypot(xx*sx,yy*sy)<=9
  def gen(V,N,P=None):
   with torch.inference_mode():
    inp=torch.cat([V,V]); v=torch.cat([N,-N]);n=len(V);times=[15,11,7,3,0]
    W=None if P is None else torch.from_numpy((.30*np.exp(-.5*(((xx[None]+32-P[:,0,None,None])*sx/4)**2+((yy[None]+32-P[:,1,None,None])*sy/4)**2))).astype('float32'))[:,None].repeat(2,1,1,1).to(dev)
    for step,t in enumerate(times):
     a=d.T[t].to(dev).reshape(1,1,1,1).expand(len(inp),1,1,1);u=net(v,inp,a)
     if W is not None:u=u*(1-W)
     if step+1<len(times):
      b=d.T[times[step+1]].to(dev);v=b.sqrt()*u+(1-b).sqrt()*(v-a.sqrt()*u)/(1-a).sqrt()
    y=inp[:,1:2]+50*u
    return ((y[:n]+y[n:])*.5)[:,0].cpu().numpy()
  for i0 in range(0,len(ids),6):
   si=ids[i0:i0+6];num=len(si);grid=np.arange(num);cx,cy=offs[si].T
   sg=np.exp(-.5*(((xx[None]+32-cx[:,None,None])*sx/2.8)**2+((yy[None]+32-cy[:,None,None])*sy/2.8)**2)).astype('float32')
   depth=np.exp(-.5*(np.array([-2,0,2],dtype='float32')/2.8)**2)
   bgv=q[si];raws=np.concatenate([bgv-a*depth[None,:,None,None]*sg[:,None] for a in ampseq]);V=torch.from_numpy(raws).to(dev)
   rngs=[np.random.default_rng(zlib.crc32(sites[j].encode())) for j in si]
   noises=[torch.from_numpy(np.tile(np.stack([rs.standard_normal((1,65,65),dtype='float32') for rs in rngs]),(3,1,1,1))).to(dev) for k in range(4)]
   rid={k:np.tile([rs.integers(k) for rs in rngs],3) for k in (1,2,4)}
   cand=[gen(V,n) for n in noises];ro=raws[:,1];ss=np.arange(len(ro)); cc=np.tile(cx,3);dd=np.tile(cy,3)
   rawmaps=np.stack([dog(raws[:,j],sx,sy) for j in range(3)],axis=1)
   baseval=peak(dog(cand[0],sx,sy),mask)[1];M=len(ro);col=np.arange(M)
   best,gate,fb,sh=cand[0],cand[0],cand[0],cand[0]; bv,gv,fv,sv=[baseval.copy() for _ in range(4)]
   for k,new in enumerate(cand,1):
    pp,vs=peak(dog(new,sx,sy),mask)
    if k>1:
     adv=vs>bv;best=update(best,new,adv);bv=np.maximum(vs,bv)
     permitted=(rawmaps[ss,:,pp[:,0],pp[:,1]]>0).sum(axis=1)>=2
     adv=(vs>gv)&permitted;gate=update(gate,new,adv);gv=np.where(adv,vs,gv)
     for name in ['f','s']:
      oldimg,prior=(fb,fv) if name=='f' else (sh,sv)
      pos,_=peak(dog(oldimg,sx,sy),mask);pos=pos if name=='f' else 64-pos
      change=gen(V,noises[k-1],pos);ns=peak(dog(change,sx,sy),mask)[1];adv=ns>prior
      if name=='f':fb=update(oldimg,change,adv);fv=np.maximum(prior,ns)
      else:sh=update(oldimg,change,adv);sv=np.maximum(prior,ns)
    if k not in (1,2,4):continue
    for strategy,y in [('raw',ro),('first',cand[0]),('random',np.stack(cand[:k])[rid[k],ss]),('best',best),('gated',gate),('feedback',fb),('sham',sh)]:
     rm=dog(y,sx,sy); jm=feature(y,sx,sy)@weights[c]
     rp,review=peak(rm,mask);jp,judge=peak(jm,mask);dist=np.hypot((jp[:,0]-cc)*sx,(jp[:,1]-dd)*sy)
     for j,(a,s) in enumerate((a,s) for a in ampseq for s in si):
      review_rows.append(dict(case=c,site=sites[s],amp=a,k=k,strategy=strategy,review=float(review[j]),judge=float(judge[j]),at_target=int(dist[j]<=4),truth_score=float(jm[j,cc[j],dd[j]]),dist_mm=float(dist[j])))
     for ai,a in enumerate(ampseq[1:],1):
      delta=y[ai*num:(ai+1)*num]-y[:num];T=-a*sg
      gain=(delta*T).sum((1,2))/(T*T).sum((1,2))
      outer=sg<np.exp(-4.5)
      spill=np.sqrt(((delta-T)**2*outer).sum((1,2))/outer.sum((1,2)))
      for j,s in enumerate(si):transfer.append(dict(case=c,site=sites[s],amp=a,k=k,strategy=strategy,gain=float(gain[j]),outer_rms_hu=float(spill[j])))
   for j,s in enumerate(si):
    sd=np.std(np.stack(cand)[:,j],axis=0);diversity.append(dict(case=c,site=sites[s],seed_sd_HU=float(np.median(sd[mask]))))
  print(c,len(ids),round(time.monotonic()-start,1),flush=True)
 save(r/'paired_transfer.csv',transfer);save(r/'seed_diversity.csv',diversity);save(r/'candidate_scores.csv',review_rows)
if __name__=='__main__': main()

from pathlib import Path
import sys,time
from render import *
sys.path.insert(0,str(r.parent/'topology'))
from topology import extract_pairs
def extract(im,raw,mask,sx,sy,anchors=None):
 f=-nd.gaussian_filter(im,(1.15/sx,1.15/sy))+nd.gaussian_filter(im,(3.6/sx,3.6/sy))
 if anchors is None:
  v=np.where(mask,f,-1.e5);mx=nd.maximum_filter(v,3);x,y=np.nonzero((mx==v)&(v>0));inds=np.argsort(v[x,y])[::-1];anchors=[]
  for k in inds:
   i,j=x[k],y[k]
   if min(i,j)<18 or i>=mask.shape[0]-18 or j>=mask.shape[1]-18:continue
   if all(np.hypot((i-a)*sx,(j-b)*sy)>=19 for a,b in anchors):anchors.append((i,j))
   if len(anchors)==10:break
 if not anchors:return -1e3,[],[],[]
 # True full scan coordinates: fixed candidate windows shared by every retry.
 h=int(np.ceil(12/min(sx,sy)))+1
 rr=np.hypot(np.arange(-h,h+1)[:,None]*sx,np.arange(-h,h+1)[None,:]*sy)<=12
 rr=np.pad(rr,((0,0),(0,0)));parts=[];ms=[];loc=[]
 for i,j in anchors:
  if min(i,j)<h or i+h>=mask.shape[0] or j+h>=mask.shape[1]:continue
  s=(slice(i-h,i+h+1),slice(j-h,j+h+1));parts.append(f[s]);ms.append(mask[s]&rr);loc.append((i,j))
 if not parts:return -1e3,[],[],[]
 scores,P,Q=extract_pairs(np.stack(parts),np.stack(ms),sx,sy);pos=[];wr=[];val=[]
 for n,(i,j) in enumerate(loc):
  if scores[n]<=0:continue
  p=P[n]+[i-h,j-h];q=Q[n]+[i-h,j-h];mid=np.rint((p+q)/2).astype(int)
  br=all(g[tuple(mid)]>.45*max(0,min(g[tuple(p)],g[tuple(q)])) for g in raw)
  target=mid if br else q;false=2*np.array([i,j])-target
  false=np.clip(false,0,np.array(mask.shape)-1);target=tuple(target);false=tuple(false)
  if not mask[false]:
   # project wrong action to anatomical tissue within the same window only
   xx,yy=np.nonzero(ms[n]);xx+=i-h;yy+=j-h
   b=int(np.argmin((xx-false[0])**2+(yy-false[1])**2));false=(xx[b],yy[b])
  pos.append(target);wr.append(false);val.append(scores[n])
 return (sum(val)/len(anchors) if val else -1e3),pos,wr,anchors
@torch.inference_mode()
def process(c,device):
 ct=ni.load(ds/'detectors-v1/ct'/f'{c}.nii');arr=np.asarray(ct.dataobj);m=np.asarray(ni.load(r/'organ'/f'{c}.nii.gz').dataobj).astype(bool);sx,sy=ct.header.get_zooms()[:2];model=strong.load_for(c,device);outs={k:arr.copy() for k in ['topo_fb','topo_sham','topo_best']};rec=[];t=time.monotonic()
 for z in np.where(m.any(axis=(0,1)))[0]:
  mask=m[:,:,z];i,j=np.nonzero(mask);pad=int(np.ceil(18/min(sx,sy)))
  sl=(slice(max(0,i.min()-pad),min(arr.shape[0],i.max()+pad+1)),slice(max(0,j.min()-pad),min(arr.shape[1],j.max()+pad+1)))
  mask=mask[sl];dist=nd.distance_transform_edt(~mask,sampling=(sx,sy));mix=(.5+.5*np.cos(np.pi*np.clip(dist-6,0,6)/6)).astype('float32')
  v=np.stack([arr[sl+(np.clip(k,0,arr.shape[-1]-1),)] for k in [z-1,z,z+1]]).astype('float32');q=torch.from_numpy(v[None]).to(device);raw=[-nd.gaussian_filter(v[s],(1.25/sx,1.25/sy))+nd.gaussian_filter(v[s],(4/sx,4/sy)) for s in [0,2]]
  rs=np.random.default_rng(100000*int(c[1:])+int(z));rs.integers(4);off=[];pcount=0
  for k in range(4):
   no=torch.from_numpy(rs.standard_normal((1,1,*mask.shape),dtype='float32')).to(device)
   if k==0:
    first=strong.synth(model,q,no)[0,0].float().cpu().numpy();bf,fp,fw,anc=extract(first,raw,mask,sx,sy)
    bv=sv=bf;sf=ff=best=first;sw=fw;sp=fp;pcount=len(fp)
   else:
    off.extend(np.hypot((a-i)*sx,(b-j)*sy) for (a,b),(i,j) in zip(sp,sw))
    w=np.stack([np.zeros(mask.shape,np.float32),cmap(fp,mask.shape,sx,sy),cmap(sw,mask.shape,sx,sy)])[:,None]
    y=strong.synth(model,q.expand(3,-1,-1,-1).contiguous(),no.expand(3,-1,-1,-1).contiguous(),torch.from_numpy(w).to(device))[:,0].float().cpu().numpy()
    for idx,im in enumerate(y):
     score,pos,wro,_=extract(im,raw,mask,sx,sy,anc)
     if idx==0 and score>bv:best,bv=im,score
     if idx==1 and score>bf:ff,bf,fp=im,score,pos
     if idx==2 and score>sv:sf,sv,sp,sw=im,score,pos,wro
  for arm,img in [('topo_fb',ff),('topo_sham',sf),('topo_best',best)]:
   assert np.isfinite(img).all();outs[arm][sl+(z,)]=np.rint(np.clip(v[1]+mix*(img-v[1]),-32768,32767)).astype('int16')
  rec.append(dict(case=c,z=z,nfirst=pcount,sham_offset_mm=np.median(off) if off else 0,accepted_score=bf,sham_score=sv))
 for arm,a in outs.items():
  folder=r/arm/'ct';folder.mkdir(parents=True,exist_ok=True);p=folder/f'{c}.partial.nii';ni.save(ni.Nifti1Image(a,ct.affine,ct.header.copy()),p);p.replace(folder/f'{c}.nii')
 add_csv(r/'results'/f'{c}_topology_render.csv',rec);print(c,len(rec),round(time.monotonic()-t,1),flush=True)
if __name__=='__main__':
 device=torch.device('cuda');torch.cuda.set_per_process_memory_fraction(.11)
 for case in sys.argv[1:]:
  if not (r/'results'/f'{case}_topology_render.csv').exists():process(case,device)

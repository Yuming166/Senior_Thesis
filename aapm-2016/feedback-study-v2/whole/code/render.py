from pathlib import Path
import sys,os,time,csv
import numpy as np,nibabel as ni
from scipy import ndimage as nd
import torch,torch.nn.functional as F
r=Path(__file__).resolve().parents[1]; ds=r.parents[1]; sys.path.insert(0,str(r.parent/'model'))
import strong
torch.set_num_threads(3)
def add_csv(p,rows):
 with p.open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def propose(y,mask,sx,sy):
 sm=nd.gaussian_filter(y,(4.5/sx,4.5/sy))-nd.gaussian_filter(y,(1.7/sx,1.7/sy))
 # simple NMS with physical distance suppression, up to 12 separated extrema
 vals=np.where(mask,sm,-np.inf); mx=nd.maximum_filter(vals,3)
 a,b=np.where((vals==mx)&(vals>0));order=np.argsort(vals[a,b],kind='stable')[::-1]
 chosen=[];sv=[]
 for k in order:
  x,j=int(a[k]),int(b[k])
  if all(((x-i)*sx)**2+((j-z)*sy)**2>=100 for i,z in chosen):
   chosen.append((x,j));sv.append(float(vals[x,j]))
   if len(sv)>=12:break
 return (sum(sv)/len(sv) if sv else -1.e5),chosen
def cmap(points,shape,sx,sy):
 p=np.zeros(shape,np.float32)
 if not points:return p
 for x,y in points:
  h=int(np.ceil(15/sx));v=int(np.ceil(15/sy));s=(slice(max(0,x-h),min(shape[0],x+h+1)),slice(max(0,y-v),min(shape[1],y+v+1)))
  xx,yy=np.ogrid[s];g=.30*np.exp(-.5*(((xx-x)*sx/4)**2+((yy-y)*sy/4)**2));np.maximum(p[s],g,out=p[s])
 return p
def wrong(points,mask):
 zz=np.nonzero(mask)
 if not points:return []
 total=np.min(zz,axis=1)+np.max(zz,axis=1)
 q=np.clip(total-np.asarray(points),0,np.array(mask.shape)-1)
 if not mask[q[:,0],q[:,1]].all():
  ii=nd.distance_transform_edt(~mask,return_distances=False,return_indices=True)
  q=ii[:,q[:,0],q[:,1]].T
 return list(map(tuple,q))
@torch.inference_mode()
def case_run(c,device):
 ct=ni.load(ds/'detectors-v1/ct'/f'{c}.nii');a=np.asarray(ct.dataobj);mi=ni.load(r/'organ'/f'{c}.nii.gz');m=np.asarray(mi.dataobj).astype(bool)
 assert m.shape==a.shape and np.allclose(mi.affine,ct.affine,atol=.001)
 sx,sy=ct.header.get_zooms()[:2]; net=strong.load_for(c,device)
 arms=['first','random','best','feedback','sham'];outs={k:a.copy() for k in arms};rec=[];t=time.monotonic()
 for z in np.where(m.any(axis=(0,1)))[0]:
  mask=m[:,:,z];i,j=np.where(mask);pad=int(np.ceil(18/min(sx,sy)))
  if not len(i):continue
  sl=(slice(max(0,i.min()-pad),min(a.shape[0],i.max()+pad+1)),slice(max(0,j.min()-pad),min(a.shape[1],j.max()+pad+1)))
  mask=mask[sl]; dist=nd.distance_transform_edt(~mask,sampling=(sx,sy));mix=(.5+.5*np.cos(np.pi*np.clip(dist-6,0,6)/6)).astype('float32')
  q_np=np.stack([a[sl+(np.clip(k,0,a.shape[-1]-1),)] for k in [z-1,z,z+1]])[None].astype('float32');q=torch.from_numpy(q_np).to(device);source=q_np[0,1]
  rs=np.random.default_rng(100000*int(c[1:])+int(z)); rand=int(rs.integers(4));rout=None;shd=[]
  for n in range(4):
   noise=torch.from_numpy(rs.standard_normal((1,1,*mask.shape),dtype='float32')).to(device)
   if n==0:
    first=strong.synth(net,q,noise) [0,0].float().cpu().numpy();vb,pb=propose(first,mask,sx,sy);fb=sh=best=first;vf=vs=vb;pf=ps=pb;plain=first
   else:
    sw=wrong(ps,mask);shd.extend(np.hypot((x-i)*sx,(y-j)*sy) for (x,y),(i,j) in zip(ps,sw))
    gm=np.stack([np.zeros(mask.shape,np.float32),cmap(pf,mask.shape,sx,sy),cmap(sw,mask.shape,sx,sy)])[:,None]
    outs3=strong.synth(net,q.expand(3,-1,-1,-1).contiguous(),noise.expand(3,-1,-1,-1).contiguous(),torch.from_numpy(gm).to(device))[:,0].float().cpu().numpy()
    plain,fc,sc=outs3;v,px=propose(plain,mask,sx,sy);vv,pp=propose(fc,mask,sx,sy);vvv,ppp=propose(sc,mask,sx,sy)
    if v>vb:best,vb=plain,v
    if vv>vf:fb,vf,pf=fc,vv,pp
    if vvv>vs:sh,vs,ps=sc,vvv,ppp
   if n==rand:rout=plain
  for key,im in zip(arms,[first,rout,best,fb,sh]):
   assert np.isfinite(im).all();outs[key][sl+(z,)]=np.rint(np.clip(source+mix*(im-source),-32768,32767)).astype(np.int16)
  rec.append(dict(case=c,z=int(z),organ_voxels=mask.sum(),review_best=vb,review_fb=vf,review_sham=vs,sham_offset_mm=np.mean(shd) if shd else 0,sham_offset_lt4_frac=np.mean(np.array(shd)<4) if shd else 0))
 for key,b in outs.items():
  d=r/key/'ct';d.mkdir(exist_ok=True,parents=True);tmp=d/f'{c}.partial.nii';ni.save(ni.Nifti1Image(b,ct.affine,ct.header.copy()),tmp);tmp.replace(d/f'{c}.nii')
 add_csv(r/'results'/f'{c}_render.csv',rec);print('done',c,len(rec),round(time.monotonic()-t,1),flush=True)
if __name__=='__main__':
 dev=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
 if dev.type=='cuda':torch.cuda.set_per_process_memory_fraction(.12);torch.set_float32_matmul_precision('high')
 for c in sys.argv[1:]:
  if not (r/'results'/f'{c}_render.csv').exists():case_run(c,dev)

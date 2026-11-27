import json,csv,time,sys
from pathlib import Path
import torch,numpy as np
from strong import HERE,ROOT,CASES,load_for,synth,Net
sys.path.insert(0,str(ROOT/'three-slice-study-v1/code'));import diffusion as old
def write(p,rows):
 with p.open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def read(p):
 with p.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def main():
 torch.set_num_threads(4);dev=torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
 if dev.type=='cuda':torch.cuda.set_per_process_memory_fraction(.085)
 refs=read(ROOT/'detectors-full-v1/results/逐病灶_两种剂量.csv')
 pats=[];les=[];bg=np.load(ROOT/'feedback-pilot-v1/bg.npz'); bgp=[]
 for case in CASES:
  ck=torch.load(old.models/f'fold{1-CASES.index(case)%2}.pt',map_location='cpu',weights_only=True)
  assert case not in ck['train'];net0=old.Net().to(dev);net0.load_state_dict(ck['weights']);net0.eval();old.T=old.T.to(dev)
  net1=load_for(case,dev)
  rng=torch.Generator().manual_seed(7000+int(case[1:]))
  p=old.patches(case,64,85000+int(case[1:]),22).float()
  ms={k:[] for k in ['raw','first_gen','larger_gen']}
  def gen(q):
   noise=torch.randn(q[:,1:2].shape,generator=rng).to(dev);q=q.to(dev)
   return old.generate(net0,q,noise,'B').cpu(),synth(net1,q,noise).cpu()
  for b in p.split(8):
   q=b[:,:3];ref=b[:,3:4];a0,a1=gen(q)
   for name,v in zip(ms,[q[:,1:2],a0,a1]):
    ms[name]+=((v-ref).abs()[:,:,15:-15,15:-15].mean((1,2,3))).tolist()
  pats.append(dict(case=case,backgrounds=len(p),**{k+'_MAE_HU':round(float(np.mean(v)),4) for k,v in ms.items()}))
  low,full=old.get(case);meta=json.loads((old.qdir/f'{case}.json').read_text())
  for m in [m for m in refs if m['病例']==case]:
   x,y,rad=map(float,[m['官方中心x像素'],m['官方中心y像素'],m['标圈半径像素']]);z=meta['instance'].index(int(m['DICOM层号_InstanceNumber']))
   h=int(np.ceil(1.5*rad))+24;s=(slice(round(x)-h,round(x)+h+1),slice(round(y)-h,round(y)+h+1))
   q=torch.from_numpy(low[s+(slice(z-1,z+2),)].transpose(2,0,1).astype('float32'))[None]
   a0,a1=gen(q);ref=full[s+(z,)];xx,yy=np.ogrid[s];dist=np.hypot(xx-x,yy-y);core=dist<=rad*.5;ring=(dist>=rad)&(dist<=rad*1.5)
   def contrast(v):return float(np.median(v[core])-np.median(v[ring]))
   row=dict(case=case,lesion=m['病灶编号'],ref_HU=contrast(ref))
   for k,v in zip(ms,[q[0,1].numpy(),a0[0,0].numpy(),a1[0,0].numpy()]):
    val=contrast(v);row[k+'_contrast_HU']=round(val,4);row[k+'_error_HU']=round(abs(val-row['ref_HU']),4)
   les.append(row)
  ix=np.where(bg['case']==case)[0];diffs=[]
  for ids in np.array_split(ix,4):
   q=torch.from_numpy(bg['q'][ids]);f=torch.from_numpy(bg['f'][ids,1:2]);a0,a1=gen(q)
   diffs.append(torch.stack([(v-f).abs()[:,:,16:-16,16:-16].mean((1,2,3)) for v in [q[:,1:2],a0,a1]],1).numpy())
  bgp.append(dict(case=case,pilot_sites=len(ix),**{k+'_MAE_HU':round(float(v),4) for k,v in zip(ms,np.concatenate(diffs).mean(0))}))
  print(case,pats[-1],flush=True)
 assert len(pats)==10 and len(les)==31
 write(HERE/'soft-tissue-validation.csv',pats);write(HERE/'lesion-validation.csv',les);write(HERE/'pilot-site-validation.csv',bgp)
 s={'held_out_patients':len(pats),'tissue_patches':sum(p['backgrounds'] for p in pats),'lesion_marks':len(les),'parameters_previous':sum(t.numel() for t in net0.parameters()),'parameters_v2':sum(t.numel() for t in net1.parameters())}
 for rows,prefix,col,fn in [(pats,'soft_tissue','MAE_HU',np.mean),(les,'lesion_contrast','error_HU',np.median),(bgp,'pilot_site','MAE_HU',np.mean)]:
  for k in ms:s[f'{prefix}__{k}']=round(float(fn([v[f'{k}_{col}'] for v in rows])),4)
  s[f'{prefix}__number_better_v2_than_v1']=sum(v[f'larger_gen_{col}']<v[f'first_gen_{col}'] for v in rows)
 (HERE/'validation.json').write_text(json.dumps(s,indent=1));print(s,flush=True)
if __name__=='__main__':main()

from pathlib import Path
import csv,json,hashlib,importlib.util,sys
import numpy as np,nibabel as ni
from scipy import ndimage as nd
root=Path(__file__).resolve().parents[1];ds=root.parents[1];out=root/'results';cases=sorted(p.stem for p in (ds/'detectors-v1/ct').glob('L*.nii'))
sys.path.insert(0,str(ds/'blind-astra-v1/code'));sp=importlib.util.spec_from_file_location('oldmatcher',ds/'blind-astra-v1/code/score.py');sm=importlib.util.module_from_spec(sp);sp.loader.exec_module(sm)
maps={d['case']:alias for alias,d in json.loads((ds/'blind-astra-v1/admin/mapping.json').read_text()).items()}
def read(p):
 with p.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def write(p,rows):
 with p.open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def candidates(c,p):
 im=ni.load(p);orig=ni.load(ds/'detectors-v1/ct'/f'{c}.nii');assert im.shape==orig.shape and np.allclose(im.affine,orig.affine,atol=.001)
 a=np.asarray(im.dataobj)==1
 if not a.any():return []
 # Bounding box yields exactly the same foreground components, order and centroids on native grid.
 box=nd.find_objects(a.astype('uint8'))[0];offs=np.array([s.start for s in box]);ids,n=nd.label(a[box],np.ones((3,3,3),np.uint8));vz=np.prod(orig.header.get_zooms()[:3]);zs=json.loads((ds/'detectors-v1/ct'/f'{c}.json').read_text())['z_mm']
 b=[]
 for ix,s in enumerate(nd.find_objects(ids),1):
  m=ids[s]==ix;areas=m.sum((0,1));kk=np.flatnonzero(areas==areas.max());k=int(kk[(len(kk)-1)//2]);x,y=np.nonzero(m[:,:,k])
  b.append(dict(case=c,alias=maps[c],candidate=f'{c}-{ix}',volume_mm3=round(float(m.sum()*vz),2),x=float(x.mean()+s[0].start+offs[0]),y=float(y.mean()+s[1].start+offs[1]),z_mm=zs[k+s[2].start+offs[2]]))
 return b
def lock_all():
 arms=['raw','fusion','first','random','best','feedback','sham','topo_fb','topo_sham','topo_best','routine']; cs={}
 for arm in arms:
  old={'raw':ds/'detectors-v1/runs/liver_lesions/candidates.csv','fusion':ds/'three-slice-study-v1/runs/liver_lesions/locked_candidates.csv','routine':ds/'detectors-full-v1/runs/liver_lesions/candidates.csv'}
  if arm in old:
   p=old[arm];assert hashlib.sha256(p.read_bytes()).hexdigest()==p.with_suffix('.sha256').read_text().strip();cs[arm]=read(p)
  else:
   pred=root/arm/'pred';cs[arm]=sum([candidates(c,pred/f'{c}.nii.gz') for c in cases],[]);p=pred/'locked_candidates.csv';write(p,cs[arm]);p.with_suffix('.sha256').write_text(hashlib.sha256(p.read_bytes()).hexdigest())
 return cs
def metrics(cs,gt,cut=0):
 chosen=[q for q in cs if float(q['volume_mm3'])>=cut]; matched=sm.match(chosen,gt,None);return set(matched.values()),len(chosen)-len(matched)
def threshold(cs,gt,budget):
 grid=[float('inf')]+sorted({float(q['volume_mm3']) for q in cs},reverse=True);opts=[]
 for t in grid:
  hits,fp=metrics(cs,gt,t)
  if fp<=budget: opts.append((len(hits),-fp,t))
 return max(opts)[2]
def score():
 cs=lock_all();refs=read(ds/'blind-astra-v1/results/reference.csv');met={q['lesion'] for q in refs if q['diagnosis']=='Cancer (metastasis)'};groups={x['病灶']:x['前期分组'] for x in read(ds/'three-slice-study-v1/results/整例检测逐病灶.csv')}
 summ=[];pat=[];ls=[];cmp={};gref={c:[q for q in refs if q['case']==c] for c in cases};rawtrain={}
 for c in cases:
  rawtrain[c]=threshold([x for x in cs['raw'] if x['case']!=c],[q for q in refs if q['case']!=c],9)
 for arm,cands in cs.items():
  cmp[arm]={}
  for rule in ['全收','留一校准1','同一原图阈值','队列描述上限1']:
   total=set();f=0;whole_t=threshold(cands,refs,10) if rule=='队列描述上限1' else None
   for c in cases:
    t=(0 if rule=='全收' else whole_t if whole_t is not None else rawtrain[c] if rule=='同一原图阈值' else threshold([p for p in cands if p['case']!=c],[q for q in refs if q['case']!=c],9))
    hits,fp=metrics([q for q in cands if q['case']==c],gref[c],t); total.update(hits);f+=fp
    pat.append({'输入':arm,'规则':rule,'病例':c,'阈值mm3':t,'命中':len(hits),'转移灶命中':len(hits&met),'未匹配候选':fp,'匹配病灶':'|'.join(sorted(hits))})
   summ.append({'输入':arm,'规则':rule,'标注数':31,'命中':len(total),'转移灶命中_总20':len(total&met),'未匹配':f,'每例未匹配':f/10,'7处重点命中':sum(groups[k]=='仅常规剂量检出' for k in total)})
   cmp[arm][rule]=total
 for q in refs:
  k=q['lesion'];a={'病灶':k,'病例':q['case'],'官方诊断':q['diagnosis'],'原始三模型分组':groups[k]}
  for arm in cs:
   for rule in ['全收','留一校准1']:a[arm+'_'+rule]=int(k in cmp[arm][rule])
  ls.append(a)
 for name,arr in [('整例复验汇总',summ),('每例命中与未匹配',pat),('逐病灶对照',ls)]:write(out/(name+'.csv'),arr)
 assert len(refs)==31 and len(met)==20 and len(cases)==10 and len(cmp['raw']['全收'])==9
 print(*[x for x in summ if x['规则'] in ('全收','留一校准1')],sep='\n')
if __name__=='__main__':score()

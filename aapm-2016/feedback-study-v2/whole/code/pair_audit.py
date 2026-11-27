from pathlib import Path
import csv
import numpy as np,nibabel as ni
from scipy import ndimage as nd
root=Path(__file__).resolve().parents[1];ds=root.parents[1];out=root/'results'
def read(p):
 with p.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
refs=read(ds/'blind-astra-v1/results/reference.csv'); old={'raw':ds/'detectors-v1/runs/liver_lesions','routine':ds/'detectors-full-v1/runs/liver_lesions','fusion':ds/'three-slice-study-v1/runs/liver_lesions'}
arms={**old,**{k:root/k/'pred' for k in ['random','best','first','feedback','sham','topo_best','topo_fb','topo_sham']}}
import json
def main():
 score=read(out/'逐病灶对照.csv');lookup={x['病灶']:x for x in score}
 c='L291'; gs={g['lesion']:g for g in refs if g['case']==c};ks=['L291_1','L291_3']; rows=[]
 loc=json.loads((ds/'detectors-v1/ct'/f'{c}.json').read_text())['instance']
 for arm,p in arms.items():
  im=ni.load(p/f'{c}.nii.gz');a=np.asarray(im.dataobj)==1;bx=nd.find_objects(a.astype('uint8'))[0];labels,n=nd.label(a[bx],np.ones((3,3,3),'uint8'));full=np.zeros(a.shape,np.uint16);full[bx]=labels
  rec={'输入':arm}
  ids=[];sets=[]
  for k in ks:
   g=gs[k];x,y,rr=[float(g[i]) for i in ['x','y','radius']];z=loc.index(int(g['instance']));cv=int(full[round(x),round(y),z]);xx,yy=np.ogrid[:full.shape[0],:full.shape[1]];v=full[:,:,z][(xx-x)**2+(yy-y)**2<=rr**2];inter=set(np.unique(v).tolist())-{0}
   ids.append(cv);sets.append(inter);rec[k+'_代表层圆内阳性像素']=sum(v>0);rec[k+'_中心连通编号']=cv;rec[k+'_正式一对一匹配']=lookup[k][arm+'_全收']
  rec['一个预测成分同时碰到两处官方圈']=int(bool(sets[0]&sets[1]));rec['两个官方中心同属一个非零预测成分']=int(ids[0]==ids[1] and ids[0]!=0)
  rows.append(rec)
 with (out/'L291相邻病例定位核对.csv').open('w',newline='',encoding='utf-8-sig') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 print(rows)
if __name__=='__main__':main()

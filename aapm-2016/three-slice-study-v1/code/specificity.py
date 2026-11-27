from pathlib import Path
import csv,json
import numpy as np,nibabel as nib
root=Path(__file__).resolve().parents[1];base=root.parent;out=root/'results'
def read(p):
    with p.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def save(p,rows):
    with p.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
refs=read(base/'blind-astra-v1/results/reference.csv');cand=read(base/'detectors-v1/runs/clip_universal/scored.csv');inv=read(base/'inventory.csv')
normal={g['case'] for g in inv if g['split']=='train' and int(g['training_annotations'])==0}
assert normal=={'L109','L333'}
rows=[]
for label,points in [('官方标注中心', refs),('无病灶标注病例的检测候选', [c for c in cand if c['case'] in normal])]:
    for g in points:
        case=g['case'];x,y,z=[float(g[k]) for k in ['x','y','z_mm']]
        im=nib.load(base/'detectors-v1/ct'/f'{case}.nii')
        pos=np.array(json.loads((base/'detectors-v1/ct'/f'{case}.json').read_text())['z_mm'])
        k=int(np.argmin(abs(pos-z)));assert np.isclose(z,pos[k])
        rad=5/im.header.get_zooms()[0];h=int(np.ceil(1.5*rad))+2
        s=(slice(round(x)-h,round(x)+h+1),slice(round(y)-h,round(y)+h+1))
        if not 0<k<len(pos)-1 or min(round(x),round(y))<h or max(round(x),round(y))+h>511:
            raise ValueError(g)
        gx,gy=np.ogrid[s];d=np.hypot(gx-x,gy-y);v=np.asarray(im.dataobj[s+(slice(k-1,k+2),)])
        cs=np.median(v[d<=rad*.5],axis=0)-np.median(v[(d>=rad)&(d<=rad*1.5)],axis=0)
        rows.append({'组':label,'病例':case,'位置':g.get('lesion') or g['candidate'],'下2mm_HU':cs[0],'中心_HU':cs[1],'上2mm_HU':cs[2],'三层同号':int(np.all(cs>0) or np.all(cs<0)),'同号且绝对差均大于5HU':int(np.all(cs>5) or np.all(cs< -5))})
save(out/'等半径标注与阴性候选.csv',rows)
for s in sorted({q['组'] for q in rows}):
    subset=[q for q in rows if q['组']==s];print(s,len(subset),sum(q['三层同号'] for q in subset),sum(q['同号且绝对差均大于5HU'] for q in subset))

from pathlib import Path
import numpy as np,nibabel as ni,csv,json
root=Path(__file__).resolve().parents[1];base=root.parent
with (base/'detectors-full-v1/results/逐病灶_两种剂量.csv').open(encoding='utf-8-sig') as f:marks=list(csv.DictReader(f))
rows=[]
for m in marks:
    c=m['病例'];x,y,r=map(float,[m['官方中心x像素'],m['官方中心y像素'],m['标圈半径像素']])
    d=base/'detectors-full-v1/ct';im=ni.load(d/f'{c}.nii');loc=json.loads((d/f'{c}.json').read_text());z=loc['instance'].index(int(m['DICOM层号_InstanceNumber']))
    h=int(np.ceil(r*1.5))+2;s=(slice(round(x)-h,round(x)+h+1),slice(round(y)-h,round(y)+h+1));gx,gy=np.ogrid[s];dist=np.hypot(gx-x,gy-y)
    v=np.asarray(im.dataobj[s+(slice(z-1,z+2),)]);center=np.median(v[dist<=.5*r],axis=0);ring=v[(dist>=r)&(dist<=1.5*r)]
    row={'病例':c,'病灶':m['病灶编号'],'环带像素数':len(ring)}
    for j,k in enumerate(['下','中心','上']):
        a=ring[:,j];keep=a>=-100
        row[k+'层环带低于负100HU比例']=round(float(1-np.mean(keep)),4);row[k+'层原始差HU']=center[j]-np.median(a)
        row[k+'层剔除低于负100HU后差HU']=center[j]-np.median(a[keep]) if np.any(keep) else ''
    rows.append(row)
out=root/'results/常规剂量环带敏感性.csv'
with out.open('w',encoding='utf-8-sig',newline='') as f:
    w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
for r in rows:
    if r['病灶'] in {'L291_5','L143_4','L067_5'}:print(r)

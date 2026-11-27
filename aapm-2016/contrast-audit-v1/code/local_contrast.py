"""Measure native paired HU from identically placed key-slice core and surrounding annulus."""
import csv
import json
from pathlib import Path

import numpy as np
import nibabel as nib

root=Path(__file__).resolve().parents[1]
project=root.parent

def read(path):
    with path.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))

def write(path, rows):
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)

def main():
    refs=read(project/'blind-astra-v1/results/reference.csv')
    paired=read(project/'detectors-full-v1/results/逐病灶_两种剂量.csv')
    lookup={r['病灶编号']:r for r in paired}
    rows=[]
    for g in sorted(refs,key=lambda r:r['lesion']):
        case=g['case']; lesion=g['lesion']; result=lookup[lesion]
        x,y,r=[float(g[f]) for f in ('x','y','radius')]
        left,right=int(np.floor(x-1.5*r)),int(np.ceil(x+1.5*r))+1
        top,bottom=int(np.floor(y-1.5*r)),int(np.ceil(y+1.5*r))+1
        assert min(left,top)>=0 and max(right,bottom)<=512
        xx,yy=np.ogrid[left:right,top:bottom]
        rad=np.hypot(xx-x,yy-y)
        core=rad<=.5*r
        ring=(rad>=r)&(rad<=1.5*r)
        doses={}
        for label,sub in [('低剂量','detectors-v1'),('常规剂量','detectors-full-v1')]:
            p=project/sub/'ct'
            loc=json.loads((p/f'{case}.json').read_text())
            k=loc['instance'].index(int(g['instance']))
            assert abs(loc['z_mm'][k]-float(g['z_mm']))<.001
            hu=np.asarray(nib.load(p/f'{case}.nii').dataobj[left:right,top:bottom,k],dtype=float)
            med_core=np.median(hu[core]); med_ring=np.median(hu[ring])
            sigma=1.4826*np.median(np.abs(hu[ring]-med_ring))
            assert sigma>0
            doses.update({label+'中心中位HU':med_core,label+'周边中位HU':med_ring,label+'绝对差HU':abs(med_core-med_ring),
                          label+'周边波动HU':sigma,label+'对比噪声比代理':abs(med_core-med_ring)/sigma})
        row={'病灶':lesion,'诊断':result['官方标注类型'],'分组':('低剂量已检出' if result['属于17处低剂量全漏']=='0' else '仅常规剂量检出' if int(result['常规剂量命中模型数']) else '两种剂量均漏'),
             '中心像素数':int(core.sum()),'周边像素数':int(ring.sum())}
        rows.append({**row,**{k:round(float(v),4) for k,v in doses.items()}})
    write(root/'results/逐病灶局部对比度.csv',rows)
    for group in ['低剂量已检出','仅常规剂量检出','两种剂量均漏']:
        sub=[r for r in rows if r['分组']==group]
        print(group,len(sub),[(k,round(float(np.median([r[k] for r in sub])),2)) for k in doses if '中位' not in k], 'ratio higher on FD',sum(r['常规剂量对比噪声比代理']>r['低剂量对比噪声比代理'] for r in sub))
    print('7 cases with values')
    for row in rows:
        if row['分组']=='仅常规剂量检出':print(row['病灶'],row['诊断'],*[row[k] for k in doses if '中位' not in k])
if __name__=='__main__':main()

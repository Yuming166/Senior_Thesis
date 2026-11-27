from pathlib import Path
import csv,json
import numpy as np,nibabel as ni
root=Path(__file__).resolve().parents[1];base=root.parent;out=root/'results'
def read(p):
    with p.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def write(p,rows):
    with p.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def main():
    marks=read(base/'detectors-full-v1/results/逐病灶_两种剂量.csv')
    old={q['病灶']:q for q in read(out/'逐病灶三层信号.csv')}
    dirs={'原图':base/'detectors-v1/ct','固定融合':root/'ct','中心A':root/'genA/ct','真实邻层B':root/'genB/ct'}
    patient=[];lesion=[]
    for p in sorted((base/'detectors-full-v1/ct').glob('*.nii')):
        f=ni.load(p);imgs={k:ni.load(v/p.name) for k,v in dirs.items()}
        assert all(i.shape==f.shape and np.allclose(i.affine,f.affine) for i in imgs.values())
        arr={k:np.asarray(i.dataobj) for k,i in imgs.items()};fd=np.asarray(f.dataobj);loc=json.loads(p.with_suffix('.json').read_text())
        # Take every fourth voxel in each in-plane direction, every native z position.
        fr=fd[::4,::4,:].astype(np.float32);mask=(fr>=-25)&(fr<=180)
        row={'病例':p.stem,'层数':f.shape[-1],'参考灰度范围内体素数':int(mask.sum())}
        for k,a in arr.items():row[k+'平均绝对误差HU']=round(float(np.mean(np.abs(a[::4,::4,:]-fr)[mask])),4)
        patient.append(row)
        for m in marks:
            if m['病例']!=p.stem:continue
            name=m['病灶编号'];x,y,r=map(float,[m['官方中心x像素'],m['官方中心y像素'],m['标圈半径像素']])
            z=loc['instance'].index(int(m['DICOM层号_InstanceNumber']))
            h=int(np.ceil(r*1.5))+1;s=(slice(round(x)-h,round(x)+h+1),slice(round(y)-h,round(y)+h+1))
            xx,yy=np.ogrid[s];rad=np.hypot(xx-x,yy-y)
            def ct(a):
                v=a[s+(z,)];return float(np.median(v[rad<=.5*r])-np.median(v[(rad>=r)&(rad<=1.5*r)]))
            ref=ct(fd);assert ref==float(old[name]['常规剂量_中心HU'])
            row={'病例':p.stem,'病灶':name,'类型':m['官方标注类型'],'分组':old[name]['分组'],'常规剂量差HU':ref}
            for k,a in arr.items():
                val=ct(a);row[k+'差HU']=val;row[k+'误差HU']=abs(val-ref)
            lesion.append(row)
    write(out/'整卷生成_患者图像误差.csv',patient);write(out/'整卷生成_逐病灶对比度.csv',lesion)
    for k in dirs:print(k,np.mean([q[k+'平均绝对误差HU'] for q in patient]),np.median([q[k+'误差HU'] for q in lesion]))
    for group in ['全部','仅常规剂量检出']:
        vals=[q for q in lesion if group=='全部' or q['分组']==group];diff=np.array([q['真实邻层B误差HU']-q['中心A误差HU'] for q in vals]);print(group,[(d,int(sum(y))) for d,y in [('better',diff<0),('equal',diff==0),('worse',diff>0)]])
if __name__=='__main__':main()

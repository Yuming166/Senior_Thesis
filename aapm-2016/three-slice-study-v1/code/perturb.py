import diffusion as d,numpy as np,json,torch
from pathlib import Path
def main():
    g=d.read(d.base/'detectors-full-v1/results/逐病灶_两种剂量.csv');rows=[]
    for fold in [0,1]:
        w=torch.load(d.models/f'fold{fold}.pt',weights_only=True,map_location='cpu')
        net=d.Net();net.load_state_dict(w['weights']);net.eval()
        for m in [m for m in g if m['病例'] not in w['train']]:
            c=m['病例'];idx=m['病灶编号'];x,y,r=map(float,[m['官方中心x像素'],m['官方中心y像素'],m['标圈半径像素']])
            a,f=d.get(c);meta=json.loads((d.qdir/f'{c}.json').read_text());k=meta['instance'].index(int(m['DICOM层号_InstanceNumber']))
            assert 5<=k<a.shape[-1]-5
            h=int(np.ceil(r*1.5))+24;s=(slice(round(x)-h,round(x)+h+1),slice(round(y)-h,round(y)+h+1));xx,yy=np.ogrid[s];rad=np.hypot(xx-x,yy-y)
            def ct(v):return float(np.median(v[rad<=r*.5])-np.median(v[(rad>=r)&(rad<=r*1.5)]))
            ref=ct(f[s+(k,)])
            qpair=[]
            for off in [0,1,5]:
                a3=np.stack([a[s+(k-off,)],a[s+(k,)],a[s+(k+off,)]],axis=0)
                qpair.append(torch.tensor(a3[None],dtype=torch.float32))
            q=torch.cat(qpair)
            for seed in [2101,2102,2103,2104]:
                n=torch.randn(q[0:1,1:2].shape,generator=torch.Generator().manual_seed(seed)).expand(3,-1,-1,-1)
                v=d.generate(net,q,n,'B')[:,0].numpy()
                row={'病例':c,'病灶':idx,'种子':seed}
                for name,sl in zip(['重复中心','真实邻层2mm','远层10mm'],v):
                    val=ct(sl);row[name+'有符号差HU']=round(val,3);row[name+'对参考误差HU']=round(abs(val-ref),3)
                rows.append(row)
    assert len(rows)==124;d.save('条件扩散_替换邻层与重复采样.csv',rows)
    for name in ['重复中心','真实邻层2mm','远层10mm']:
        per=[[r[name+'对参考误差HU'] for r in rows if r['病灶']==i] for i in sorted({r['病灶'] for r in rows})];print(name,np.median(np.mean(per,axis=1)))
if __name__=='__main__':main()

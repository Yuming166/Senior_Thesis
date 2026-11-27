from pathlib import Path
import json,csv,sys,time
import numpy as np, nibabel as nib,torch
from torch import nn
import torch.nn.functional as F
torch.set_num_threads(4)
r=Path(__file__).resolve().parents[1]; base=r.parent; out=r/'results'; models=r/'diffusion-models';models.mkdir(exist_ok=True)
qdir=base/'detectors-v1/ct';fdir=base/'detectors-full-v1/ct';cases=sorted(p.stem for p in qdir.glob('L*.nii'))
T=np.cos((np.arange(1,17)/16*.99+.008)/1.008*np.pi/2)**2
T=torch.tensor(T,dtype=torch.float32)
def read(p):
    with p.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def save(name,rows):
    with (out/name).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def get(case):
    a,b=[nib.load(d/f'{case}.nii') for d in (qdir,fdir)]
    assert np.allclose(a.affine,b.affine) and a.shape==b.shape
    return np.asarray(a.dataobj),np.asarray(b.dataobj)
def patches(case,n,seed,hw=15):
    a,b=get(case); rng=np.random.default_rng(seed);arr=[]
    while len(arr)<n:
        i,j=rng.integers(hw+1,512-hw-1,2); k=rng.integers(1,a.shape[-1]-1)
        sl=(slice(i-hw,i+hw+1),slice(j-hw,j+hw+1))
        if not -25<a[i,j,k]<180:continue
        slab=a[sl+(slice(k-1,k+2),)].transpose(2,0,1)
        arr.append(np.concatenate([slab,b[sl+(k,)][None]],axis=0))
    return torch.from_numpy(np.stack(arr))
class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.f=nn.Sequential(nn.Conv2d(5,20,3,padding=1),nn.SiLU(),nn.Conv2d(20,20,3,padding=1),nn.SiLU(),nn.Conv2d(20,20,3,padding=1),nn.SiLU(),nn.Conv2d(20,1,3,padding=1))
    def forward(self,yt,q,t):
        c=q[:,1:2]
        v=torch.cat([yt,((c-60)/100).clamp(-8,8),((q[:,0:1]-c)/60).clamp(-10,10),((q[:,2:3]-c)/60).clamp(-10,10),t.expand_as(c)],dim=1)
        return self.f(v)
def fit(pats,fold,train):
    torch.manual_seed(170+fold)
    net=Net(); optim=torch.optim.Adam(net.parameters(),lr=.001)
    for step in range(650):
        b=pats[torch.randint(len(pats),(16,))].float()
        q=b[:,:3].clone();gt=b[:,3:4];ctr=q[:,1:2];res=(gt-ctr)/50
        which=torch.rand(len(b))<.5
        q[which]=q[which,1:2].expand(-1,3,-1,-1).clone()
        a=T[torch.randint(len(T),(len(b),))][:,None,None,None]
        yt=a.sqrt()*res+(1-a).sqrt()*torch.randn_like(res)
        pred=net(yt,q,a)
        loss=F.mse_loss(pred[:,:,4:-4,4:-4],res[:,:,4:-4,4:-4])
        optim.zero_grad();loss.backward();optim.step()
    torch.save({'weights':net.state_dict(),'train':train,'steps':650,'alpha_bar':T},models/f'fold{fold}.pt')
    return net.eval()
@torch.inference_mode()
def generate(net,q,noise,mode):
    if mode=='A': q=q[:,1:2].expand(-1,3,-1,-1)
    q=torch.cat([q,q])
    v=torch.cat([noise,-noise])
    times=[15,11,7,3,0]
    for i,t in enumerate(times):
        a=T[t].reshape(1,1,1,1).expand(q.shape[0],1,1,1)
        u=net(v,q,a)
        if i+1<len(times):
            an=T[times[i+1]]
            v=an.sqrt()*u+(1-an).sqrt()*(v-a.sqrt()*u)/(1-a).sqrt()
    y=q[:,1:2]+50*u
    first,second=y.chunk(2);return (first+second)/2
def evaluate(net,fold,held,rows,patchstats):
    marks=read(base/'detectors-full-v1/results/逐病灶_两种剂量.csv')
    for case in held:
        rng=torch.Generator().manual_seed(7000+int(case[1:])); p=patches(case,64,85000+int(case[1:]),22).float()
        ms={k:[] for k in ['低剂量','仅中心A','真实邻层B','重复中心C']}
        for batch in p.split(8):
            q=batch[:,:3];ref=batch[:,3:4];noise=torch.randn(q[:,1:2].shape,generator=rng)
            a=generate(net,q,noise,'A');b=generate(net,q,noise,'B');c=generate(net,q[:,1:2].expand(-1,3,-1,-1).contiguous(),noise,'B')
            assert torch.allclose(a,c,atol=.0001)
            for k,v in zip(ms,[q[:,1:2],a,b,c]):
                ms[k].extend((v-ref).abs()[:,:,15:-15,15:-15].mean(dim=(1,2,3)).tolist())
        patchstats.append({'病例':case,'训练折':fold,'未按标注选取的图块数':len(p),**{k+'平均MAE_HU':round(float(np.mean(v)),3) for k,v in ms.items()}})
        low,full=get(case); meta=json.loads((qdir/f'{case}.json').read_text())
        for m in [m for m in marks if m['病例']==case]:
            x,y,rad=map(float,(m['官方中心x像素'],m['官方中心y像素'],m['标圈半径像素']))
            k=meta['instance'].index(int(m['DICOM层号_InstanceNumber']));h=int(np.ceil(1.5*rad))+24
            s=(slice(round(x)-h,round(x)+h+1),slice(round(y)-h,round(y)+h+1))
            q=torch.from_numpy(low[s+(slice(k-1,k+2),)].transpose(2,0,1).astype('float32'))[None]
            ref=full[s+(k,)]
            noise=torch.randn(q[:,1:2].shape,generator=rng)
            a,b=[generate(net,q,noise,mode)[0,0].numpy() for mode in ['A','B']]
            gx,gy=np.ogrid[s];d=np.hypot(gx-x,gy-y)
            assert q.shape[-1]==2*h+1 and np.any(d<=.5*rad)
            def ct(v):return float(np.median(v[d<=.5*rad])-np.median(v[(d>=rad)&(d<=1.5*rad)]))
            row={'病例':case,'病灶':m['病灶编号'],'训练折':fold}
            for name,v in [('低剂量',q[0,1].numpy()),('仅中心A',a),('真实邻层B',b),('常规剂量',ref)]:
                row[name+'差HU']=round(ct(v),4);row[name+'对参考误差HU']=round(abs(ct(v)-ct(ref)),4)
            rows.append(row)
def main():
    rows=[];stats=[]
    for fold in [0,1]:
        train=cases[fold::2];held=cases[1-fold::2]
        assert not set(train)&set(held) and len(train)==len(held)==5
        p=torch.cat([patches(c,448,31000+int(c[1:])) for c in train])
        print('fit',fold,train,flush=True)
        net=fit(p,fold,train); print('held',fold,held,flush=True)
        evaluate(net,fold,held,rows,stats)
    assert len(rows)==31 and len(stats)==10
    save('条件扩散_逐病灶.csv',sorted(rows,key=lambda v:v['病灶']));save('条件扩散_各患者图块.csv',sorted(stats,key=lambda v:v['病例']))
if __name__=='__main__':main()

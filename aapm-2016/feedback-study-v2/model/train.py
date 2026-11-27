import os,argparse,sys,time,json,math
from pathlib import Path
import numpy as np,nibabel as nib,torch
from torch.nn import functional as F
from strong import Net,CASES,HERE,ROOT
def randpatch(c):
    ims=[np.asarray(nib.load(ROOT/w/'ct'/f'{c}.nii').dataobj) for w in ['detectors-v1','detectors-full-v1']]
    a,b=ims;g=np.random.default_rng(92100+int(c[1:]));arr=[];h=24
    while len(arr)<1408:
        i,j=g.integers(h+1,512-h-1,size=2);k=g.integers(1,a.shape[-1]-1)
        # 80% random soft-tissue centers, 20% arbitrary tissue (bone, fat, lung also represented).
        if not ((-40<a[i,j,k]<210) if len(arr)%5 else (-800<a[i,j,k]<1400)):continue
        s=(slice(i-h,i+h),slice(j-h,j+h))
        arr.append(np.stack([a[s+(k-1,)],a[s+(k,)],a[s+(k+1,)],b[s+(k,)]]))
    return torch.from_numpy(np.stack(arr))
def fit(fold,dev,steps):
    train=CASES[fold::2];held=CASES[1-fold::2];torch.manual_seed(2345+fold);torch.set_num_threads(3)
    print(fold,'training',train,'held',held,flush=True)
    data=torch.cat([randpatch(c) for c in train])
    print('sampled',len(data),flush=True)
    net=Net().to(dev,memory_format=torch.channels_last);opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.0001)
    gen=torch.Generator().manual_seed(7813+fold)
    start=time.monotonic();scale=torch.amp.GradScaler('cuda',enabled=dev.startswith('cuda'))
    for step in range(steps):
        ids=torch.randint(len(data),(20,),generator=gen); p=data[ids].to(dev).float()
        if step%2:p=p.flip([-2])
        if step%4<2:p=p.flip([-1])
        if step%8<4:p=p.transpose(2,3)
        if step%16<8:p=p[:,[2,1,0,3]]
        q,ref=p[:,:3],p[:,3:4]
        # conditional mean supervises all samples. Diffusion learns residual appearance about that mean on a separate branch.
        with torch.autocast(device_type=dev.split(':')[0],dtype=torch.float16,enabled=dev.startswith('cuda')):
            m,ctx=net.cond(q)
            tg=(ref-q[:,1:2])/50
            err=(m-tg)[:,:,6:-6,6:-6]; meanloss=F.smooth_l1_loss(err,torch.zeros_like(err),beta=.32)
            u=(ref-q[:,1:2]-50*m.detach())/25
            t=torch.rand((len(q),1,1,1),device=q.device)
            a=(torch.cos((.008+.99*t)/1.008*math.pi/2)**2).clamp(.00025,.998)
            v=a.sqrt()*u+(1-a).sqrt()*torch.randn_like(u)
            pred=net.pred(v,ctx.detach(),m.detach(),a)
            noiseerr=(pred-u)[:,:,6:-6,6:-6];diffusionloss=F.smooth_l1_loss(noiseerr,torch.zeros_like(noiseerr),beta=.55)
            loss=meanloss+.40*diffusionloss
        lr=.00016+.00085*.5*(1+math.cos(math.pi*step/steps))
        for pg in opt.param_groups:pg['lr']=lr
        opt.zero_grad(set_to_none=True);scale.scale(loss).backward();scale.unscale_(opt);torch.nn.utils.clip_grad_norm_(net.parameters(),2);scale.step(opt);scale.update()
        if (step+1)%150==0:print('fold',fold,'step',step+1,'loss',round(loss.item(),4),'seconds',round(time.monotonic()-start,1),flush=True)
    path=HERE/f'strong_fold{fold}.pt';tmp=path.with_suffix('.tmp');net=net.cpu()
    torch.save(dict(weights=net.state_dict(),train=train,held=held,steps=steps,params=sum(x.numel() for x in net.parameters())),tmp);tmp.replace(path)
    print('saved',path,flush=True)
if __name__=='__main__':
    pa=argparse.ArgumentParser();pa.add_argument('fold',type=int);pa.add_argument('--device',default='cuda:0');pa.add_argument('--steps',type=int,default=1300);a=pa.parse_args()
    if a.device.startswith('cuda'):torch.cuda.set_per_process_memory_fraction(.13,torch.device(a.device))
    fit(a.fold,a.device,a.steps)

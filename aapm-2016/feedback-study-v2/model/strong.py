"""Conditional location/scale residual diffusion. Spatial axes follow the native NIfTI (X,Y)."""
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
CASES=sorted(p.stem for p in (ROOT/'detectors-v1/ct').glob('L*.nii'))
TIMES=(.00025,.22,.68,.96)
def conv(i,o,k=3):
    return nn.Conv2d(i,o,k,padding=k//2)
class Block(nn.Module):
    def __init__(self,c):super().__init__();self.f=nn.Sequential(conv(c,c),nn.SiLU(),conv(c,c))
    def forward(self,x):return x+.5*self.f(x)
class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem=nn.Sequential(conv(4,16),nn.SiLU(),Block(16))
        self.enc1=nn.Sequential(conv(16,24),nn.SiLU(),Block(24))
        self.enc2=nn.Sequential(conv(24,32),nn.SiLU(),Block(32),Block(32))
        self.up1=nn.Sequential(conv(32+24,24,1),nn.SiLU(),Block(24))
        self.up0=nn.Sequential(conv(24+16,16,1),nn.SiLU(),Block(16))
        self.mean=conv(16,1)
        self.ctx=conv(16,8,1)
        self.denoise=nn.Sequential(conv(11,16),nn.SiLU(),Block(16),conv(16,1))
    def cond(self,q):
        c=q[:,1:2]
        # smooth anatomical field + local residual channels; all normalized in fixed HU units.
        local=F.avg_pool2d(F.pad(c,(2,2,2,2),mode='replicate'),5,1)
        x=torch.cat([((c-60)/140).clamp(-8,8),((q[:,0:1]-c)/60).clamp(-10,10),((q[:,2:3]-c)/60).clamp(-10,10),((c-local)/50).clamp(-8,8)],1)
        l0=self.stem(x);l1=self.enc1(F.avg_pool2d(l0,2,2,ceil_mode=True));l2=self.enc2(F.avg_pool2d(l1,2,2,ceil_mode=True))
        up=self.up1(torch.cat([F.interpolate(l2,size=l1.shape[-2:],mode='nearest'),l1],1))
        u=self.up0(torch.cat([F.interpolate(up,size=l0.shape[-2:],mode='nearest'),l0],1))
        m=self.mean(u).float();ctx=self.ctx(u);return m,ctx
    def pred(self,v,ctx,m,a):
        return self.denoise(torch.cat([v,ctx,m,a.expand_as(v)],1)).float()

def load_for(case,device='cpu'):
    if case not in CASES:raise KeyError(f'No independently held-out checkpoint for {case}')
    fold=1-CASES.index(case)%2
    ck=torch.load(HERE/f'strong_fold{fold}.pt',map_location='cpu',weights_only=True)
    assert case in ck['held'] and case not in ck['train']
    net=Net();net.load_state_dict(ck['weights']);return net.to(device=device,memory_format=torch.channels_last).eval()

@torch.inference_mode()
def synth(model,q,noise,center=None):
    assert q.ndim==4 and q.shape[1]==3 and q[:,1:2].shape==noise.shape
    if center is not None: assert center.shape==noise.shape or center.shape==(1,1,*q.shape[-2:])
    B=len(q);device=q.device; q=q.float(); noise=noise.float()
    with torch.autocast(device_type=device.type,dtype=torch.float16,enabled=device.type=='cuda'):
        m,ctx=model.cond(q)
        D=lambda u:torch.cat([u,u],0)
        ctx=D(ctx);m2=D(m)
        v=torch.cat([noise,-noise],0)
        for i,ta in enumerate(TIMES):
            a=torch.full((2*B,1,1,1),ta,device=device)
            clean=model.pred(v,ctx,m2,a)
            # Parameterization: mean correction is 50 HU/unit, centered posterior residual is 25 HU/unit.
            if center is not None:
                clean=clean*(1-D(center))-2*m2*D(center)
            if i!=len(TIMES)-1:
                b=TIMES[i+1]
                v=b**.5*clean+(1-b)**.5*(v-ta**.5*clean)/(1-ta)**.5
        return q[:,1:2]+50*m+25*(clean[:B]+clean[B:])*.5

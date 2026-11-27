"""Train a single three-dimensional observer with precise and weak-label supervision."""
from time import monotonic

import numpy as np
from scipy import ndimage
import torch
from torch import nn
import torch.nn.functional as F

from common3d_data import EXP, RNG_SEED, SPACING, setup
from common3d_mayo import TRAIN_ARMS
from shared_common import read, save, sha, write_rows


PATCH=(48,48,32)
INFER=(64,64,48)
PRE_STEPS=9000
ADAPT_STEPS=1000


class Block(nn.Module):
    def __init__(self,cin,cout,stride=1):
        super().__init__()
        self.net=nn.Sequential(nn.Conv3d(cin,cout,3,stride=stride,padding=1,bias=False),
            nn.GroupNorm(4,cout),nn.SiLU(),nn.Conv3d(cout,cout,3,padding=1,bias=False),
            nn.GroupNorm(4,cout),nn.SiLU())

    def forward(self,x):
        return self.net(x)


class Reader(nn.Module):
    def __init__(self):
        super().__init__()
        self.low=Block(1,16)
        self.middle=Block(16,32,2)
        self.high=Block(32,56,2)
        self.context=Block(56,72,2)
        self.deep=Block(72+56,56)
        self.decode=Block(56+32,32)
        self.out=Block(32+16,16)
        self.head=nn.Conv3d(16,4,1)
        with torch.no_grad():
            self.head.bias[3]=-3.5

    def forward(self,x):
        a=self.low(x)
        b=self.middle(a)
        c=self.high(b)
        e=self.context(c)
        h=self.deep(torch.cat([F.interpolate(e,size=c.shape[2:],mode="trilinear",align_corners=False),c],dim=1))
        d=self.decode(torch.cat([F.interpolate(h,size=b.shape[2:],mode="trilinear",align_corners=False),b],dim=1))
        return self.head(self.out(torch.cat([F.interpolate(d,size=a.shape[2:],mode="trilinear",align_corners=False),a],dim=1)))


def normalize(x):
    return (np.clip(x,-135,240).astype(np.float32)-50)/95.


def patch(a,center,zero):
    start=np.rint(center).astype(int)-np.asarray(PATCH)//2
    end=start+PATCH
    left=np.maximum(start,0)
    right=np.minimum(end,a.shape)
    assert np.all(right>left)
    picked=a[tuple(slice(i,j) for i,j in zip(left,right))]
    widths=list(zip(left-start,end-right))
    return np.pad(picked,widths,constant_values=zero)


def tensor(x,device):
    return torch.from_numpy(np.ascontiguousarray(np.moveaxis(x,-1,-3))).to(device,non_blocking=True)


def dice_cost(logits,target):
    p=logits.float().sigmoid()
    axes=(-1,-2,-3)
    v=2*(p*target).sum(dim=axes)+1.
    z=p.sum(dim=axes)+target.sum(dim=axes)+1.
    return (1-v/z).mean()


def dense_loss(logits,labels,vessel_valid):
    labels=labels.float()
    tumor,organ,v,center=logits.unbind(1)
    target,liver,vessels,heatmap=labels.unbind(1)
    raw=F.binary_cross_entropy_with_logits(tumor.float(),target,reduction="none")
    domain=.20+.80*liver
    weights=domain+5*target
    t=(raw*weights).sum()/weights.sum()+1.45*dice_cost(tumor,target)
    hepatic=F.binary_cross_entropy_with_logits(organ.float(),liver)+dice_cost(organ,liver)
    vascular=v.sum()*0.
    if any(vessel_valid):
        m=torch.tensor(vessel_valid,dtype=torch.bool,device=v.device)
        u=vessels[m]
        w=1+5*u
        vascular=(F.binary_cross_entropy_with_logits(v[m].float(),u,reduction="none")*w).sum()/w.sum()+dice_cost(v[m],u)
    prob=center.float().sigmoid().clamp(min=1.e-5,max=1-1.e-5)
    peak=heatmap>=.999
    opposite=(1-heatmap).pow(4)
    missed=-((1-prob).square()*prob.log()*peak).sum()
    spurious=-(prob.square()*(1-prob).log()*opposite*(~peak)).sum()
    confidence=(missed+spurious)/peak.sum().clamp_min(1)
    return t+.75*hepatic+.20*vascular+.14*confidence


def center_targets(mask):
    objects,n=ndimage.label(mask,structure=np.ones((3,3,3),dtype=np.uint8))
    sizes=np.bincount(objects.ravel())
    centers=[]
    for label,si in enumerate(ndimage.find_objects(objects),1):
        if sizes[label]<3 and n>1:
            continue
        pts=np.argwhere(objects[si]==label)
        coords=np.asarray([s.start for s in si])+pts[np.argmin(((pts-pts.mean(0))**2).sum(axis=1))]
        centers.append(coords)
    if not len(centers):
        p=np.argwhere(mask)[0]
        centers.append(p)
    heat=np.zeros(mask.shape,dtype=np.float16)
    for xyz in centers:
        box=tuple(slice(max(0,int(x)-int(np.ceil(8.4/s))),min(n,int(x)+int(np.ceil(8.4/s))+1))
                  for x,s,n in zip(xyz,SPACING,mask.shape))
        window=np.ogrid[tuple(box)]
        d=sum(((g-x)*s)**2 for g,x,s in zip(window,xyz,SPACING))
        heat[box]=np.maximum(heat[box],np.exp(-.5*d/2.8**2))
    return np.asarray(centers),heat


def load_cases():
    plan=setup()
    path=EXP/"admin/crlm_train_ready.json"
    checked=read(path if path.is_file() else EXP/"admin/crlm_complete.json")["valid"]
    crlm={}
    for c in checked["train"]:
        assert plan["crlm"][c]["role"]=="train"
        p=EXP/"crlm"/(c+".npz")
        stamp=read(p.with_suffix(".json"))
        assert stamp["sha256"]==sha(p)
        with np.load(p) as d:
            a={k:d[k] for k in d.files}
        # Use a thinned list to keep sampling tables compact.
        a["targets"],a["center"]=center_targets(a["tumor"]>0)
        a["parenchyma"]=np.argwhere(a["liver"][::2,::2,::2]>0)*2
        a["vessel_samples"]=np.argwhere((a["vessel"]>0)[::2,::2,::2])*2
        assert len(a["targets"]) and len(a["parenchyma"])
        a["vessel_valid"]=stamp["vessel_label_present"]
        crlm[c]=a
    mayo={}
    for c in plan["mayo_train"]:
        p=EXP/"mayo"/(c+".npz")
        stamp=read(p.with_suffix(".json"))
        assert stamp["sha256"]==sha(p)
        with np.load(p) as d:
            a={k:d[k] for k in d.files}
        a["points"]=stamp["points"]
        mayo[c]=a
    return crlm,mayo


def pool_point_response(logits,jitter,radius,channel=3):
    xyz=np.asarray(PATCH)//2-np.asarray(jitter)
    coords=[np.arange(n)-k for n,k in zip(PATCH,xyz)]
    a,b,c=np.meshgrid(*coords,indexing="ij",sparse=True)
    mask=(a*SPACING[0])**2+(b*SPACING[1])**2+(c*SPACING[2])**2<=radius**2
    m=tensor(mask,logits.device)
    selected=logits[:,channel][:,m].float()
    # A mean of the best-supported voxels supervises only the verified center.
    return selected.topk(min(8,selected.shape[-1]),dim=-1).values.mean(-1)


def run():
    plan=setup()
    torch.set_num_threads(4)
    torch.manual_seed(RNG_SEED)
    torch.backends.cudnn.benchmark=True
    device=torch.device("cuda")
    torch.cuda.set_per_process_memory_fraction(.16)
    model=Reader().to(device)
    assert sum(p.numel() for p in model.parameters())>100_000
    crlm,mayo=load_cases()
    assert crlm and len(mayo)==10
    rng=np.random.default_rng(RNG_SEED)
    def every(ids):
        while True:
            yield from rng.permutation(ids)
    cr=every(sorted(crlm))
    ma=every(sorted(mayo))
    optim=torch.optim.AdamW(model.parameters(),lr=.0008,weight_decay=.0001)
    amp=torch.amp.GradScaler("cuda")
    logs=[]
    def dense():
        x,y,seg=[],[],[]
        for j in range(2):
            a=crlm[next(cr)]
            names="targets" if j==0 or rng.random()<.30 else "parenchyma"
            if names=="parenchyma" and len(a["vessel_samples"]) and rng.random()<.32:
                names="vessel_samples"
            mid=a[names][rng.integers(len(a[names]))]+rng.integers(-7,8,size=3)
            image=patch(a["ct"],mid,-200)
            labels=np.stack([patch(a[k],mid,0) for k in ("tumor","liver","vessel","center")])
            for axis in range(2):
                if rng.random()<.5:
                    image=np.flip(image,axis)
                    labels=np.flip(labels,axis+1)
            x.append(image)
            y.append(labels)
            seg.append(a["vessel_valid"])
        inputs=tensor(normalize(np.asarray(x)[:,None]),device)
        labels=tensor(np.asarray(y),device)
        return dense_loss(model(inputs),labels,seg)
    def weak(step):
        a=mayo[next(ma)]
        same=[x for x in a["points"] if x["is_metastasis"]==(step%4!=0)]
        points=same or a["points"]
        q=points[int(rng.integers(len(points)))]
        jitter=rng.integers(-6,7,size=3)
        mid=np.rint(q["xyz"]).astype(int)+jitter
        x=tensor(normalize(np.stack([patch(a[v],mid,-200) for v in TRAIN_ARMS])[:,None]),device)
        p=model(x)
        summary=pool_point_response(p,jitter,q["center_radius_mm"])
        mask_summary=pool_point_response(p,jitter,q["center_radius_mm"],channel=0)
        target=torch.full_like(summary,float(q["is_metastasis"]))
        liver=tensor(np.tile(patch(a["liver"],mid,0)[None],(3,1,1,1)),device)
        low_gate=F.binary_cross_entropy_with_logits(p[:,1].float(),liver.float())
        return F.binary_cross_entropy_with_logits(summary,target)+.18*F.binary_cross_entropy_with_logits(mask_summary,target)+.15*low_gate
    def phase(name,steps):
        start=monotonic()
        for t in range(1,steps+1):
            optim.zero_grad(set_to_none=True)
            with torch.autocast("cuda",dtype=torch.float16):
                loss=dense() if name=="pretrain" or t%3==0 else weak(t)
            amp.scale(loss).backward()
            amp.unscale_(optim)
            torch.nn.utils.clip_grad_norm_(model.parameters(),8.)
            amp.step(optim)
            amp.update()
            if t%100==0 or t==1:
                val=float(loss.detach())
                assert np.isfinite(val)
                row=dict(phase=name,update=t,loss=val,seconds=monotonic()-start)
                logs.append(row)
                print(row,flush=True)
        path=EXP/"weights"/(name+".pt")
        tmp=path.with_suffix(".part")
        torch.save(model.state_dict(),tmp)
        tmp.replace(path)
        return path
    before=phase("pretrain",PRE_STEPS)
    save(EXP/"weights/pretrain.json",dict(sha256=sha(before),training_cases=sorted(crlm),steps=PRE_STEPS,
         initialized_from="random",clinical_masks=["CRLM tumor","liver","portal and hepatic veins"]))
    for param in optim.param_groups:
        param["lr"]=.00008
    after=phase("common",ADAPT_STEPS)
    write_rows(EXP/"results/观察器训练轨迹.csv",logs)
    save(EXP/"weights/common.json",dict(sha256=sha(after),crlm_train=sorted(crlm),mayo_train=sorted(mayo),
         training_variants=list(TRAIN_ARMS),mayo_steps=ADAPT_STEPS,replay_every_three=True,
         active_variants_each_mayo_update=3,non_target_unlabeled_tumor_loss_ignored=True,
         mayo_development_seen=False,pretrain_sha256=sha(before)))


if __name__=="__main__":
    run()

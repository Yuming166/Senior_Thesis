"""Apply one frozen 3D checkpoint to all image variants without reading lesion labels."""
import argparse
from itertools import product
from time import monotonic

import nibabel as nib
import numpy as np
import torch
from scipy import ndimage

from common3d_data import EXP, SPACING, setup
from common3d_mayo import EVAL_ARMS, scale_for, standardized, view_paths
from common3d_train import INFER, Reader, normalize, tensor
from shared_common import read, save, sha, write_rows
from shared_score import stored_geometry


def starts(n,k):
    return sorted(set([*range(0,n-k+1,k//2),n-k]))


@torch.inference_mode()
def scan(model,x):
    win=np.asarray(INFER)
    pad=np.maximum(0,win-np.asarray(x.shape))
    x=np.pad(x,tuple(zip(np.zeros(3,dtype=int),pad)),constant_values=-200)
    pos=list(product(*(starts(n,w) for n,w in zip(x.shape,win))))
    axes=[np.clip(np.hanning(i+2)[1:-1],.025,None).astype(np.float32) for i in win]
    weight=axes[0][:,None,None]*axes[1][None,:,None]*axes[2][None,None,:]
    accum=np.zeros((4,*x.shape),np.float32)
    count=np.zeros(x.shape,np.float32)
    for offset in range(0,len(pos),6):
        batch=pos[offset:offset+6]
        sl=[tuple(slice(o,o+w) for o,w in zip(p,win)) for p in batch]
        v=np.stack([x[s] for s in sl])
        j=tensor(normalize(v[:,None]),next(model.parameters()).device)
        with torch.autocast("cuda",dtype=torch.float16):
            p=model(j).float().sigmoid().cpu().numpy()
        prob=np.moveaxis(p,2,-1)
        for s,response in zip(sl,prob,strict=True):
            accum[(slice(None),*s)]+=response*weight
            count[s]+=weight
    assert count.min()>0
    crop=tuple(slice(0,n-e) for n,e in zip(x.shape,pad))
    return (accum/count)[(slice(None),*crop)]


def hepatic(p):
    bm=p>=.35
    areas,n=ndimage.label(bm)
    if not n:
        return np.ones(p.shape,dtype=bool),False
    sizes=np.bincount(areas.ravel())
    sizes[0]=0
    organ=ndimage.binary_fill_holes(areas==sizes.argmax())
    return ndimage.binary_dilation(organ,iterations=4),True


def proposals(p,domain,limit=50):
    maxima=(ndimage.maximum_filter(p,size=3)==p)&domain
    coords=np.argwhere(maxima)
    vals=p[maxima]
    if len(vals)>5000:
        relevant=np.argpartition(vals,-5000)[-5000:]
        coords,vals=coords[relevant],vals[relevant]
    order=np.argsort(-vals,kind="stable")
    retained=[]
    physical=coords*np.asarray(SPACING)
    for i in order:
        if all(np.linalg.norm(physical[j]-physical[i])>=6.0 for j in retained):
            retained.append(i)
            if len(retained)==limit:
                break
    return [(coords[i],float(vals[i])) for i in retained]


def candidate_confidence(p):
    return .72*p[3]+.28*p[0]


def get_model(name):
    path=EXP/"weights"/(name+".pt")
    signature=sha(path)
    assert signature==read(path.with_suffix(".json"))["sha256"]
    model=Reader().to("cuda").eval()
    model.load_state_dict(torch.load(path,map_location="cuda",weights_only=True))
    return model,signature


def mayo(one,signature,case):
    paths=view_paths(case,test=True)
    frames=stored_geometry(case)
    base=nib.load(paths["low"])
    assert nib.aff2axcodes(base.affine)==("L","P","S")
    native=np.arange(base.shape[2])
    zooms=base.header.get_zooms()[:3]
    factor,mapping=scale_for(base.shape,zooms)
    for arm,path in paths.items():
        begin=monotonic()
        out=EXP/"predictions"/case/(arm+".json")
        if out.is_file():
            r=read(out)
            assert r["weights"]==signature and r["input_sha256"]==sha(path)
            continue
        img=nib.load(path)
        assert img.shape==base.shape and np.array_equal(img.affine,base.affine)
        a=standardized(img.get_fdata(dtype=np.float32),factor)
        p=scan(one,a)
        region,valid=hepatic(p[1])
        result=[]
        for idx,(point,score) in enumerate(proposals(candidate_confidence(p),region),1):
            x,y,z=point/mapping
            z_mm=float(np.interp(z,native,frames["z_mm"]))
            result.append(dict(case=case,alias=case,candidate=f"{case}-3D-{idx:03d}",
                 rank=idx,x=float(x),y=float(y),z=float(z),z_mm=z_mm,score=score))
        assert result
        save(out,dict(case=case,arm=arm,weights=signature,input_sha256=sha(path),
             candidate_limit=50,detector_own_liver_mask_available=valid,seconds=monotonic()-begin,
             label_used_for_proposal=False,candidates=result))
        print(case,arm,len(result),valid,round(monotonic()-begin,2),flush=True)


def structural(model):
    state=read(EXP/"admin/crlm_complete.json")
    rows=[]
    for c in state["valid"]["validation"]:
        path=EXP/"crlm"/(c+".npz")
        with np.load(path) as d:
            image=d["ct"]
            gt=np.stack([d["tumor"],d["liver"],d["vessel"]]).astype(bool)
        probs=scan(model,image)
        p=probs[:3]>=.50
        dice=[]
        for observed,ref in zip(p,gt,strict=True):
            dice.append(float(2*(observed&ref).sum()/(observed.sum()+ref.sum())) if ref.any() else "")
        region,_=hepatic(probs[1])
        prop=proposals(candidate_confidence(probs),region)
        components,n=ndimage.label(gt[0],structure=np.ones((3,3,3),dtype=np.uint8))
        matched=set()
        for xyz,score in prop[:10]:
            s=tuple(slice(max(0,v-int(np.ceil(4/w))),min(v+int(np.ceil(4/w))+1,k))
                    for v,w,k in zip(xyz,SPACING,components.shape))
            matched.update(int(v) for v in np.unique(components[s]) if v)
        rows.append(dict(case=c,tumor_dice=dice[0],liver_dice=dice[1],vessel_dice=dice[2],
             reference_components=n,components_near_top10=len(matched),predicted_volume_fraction=float(p[0].mean())))
        print(c,rows[-1],flush=True)
    write_rows(EXP/"results/CRLM留出验证_预训练结构指标.csv",rows)
    save(EXP/"admin/structure_validated.json",dict(cases=len(rows),checkpoint="pretrain",
             no_locked_test_used=True))


def run(role,part):
    plan=setup()
    torch.set_num_threads(4)
    torch.cuda.set_per_process_memory_fraction(.16)
    torch.backends.cudnn.benchmark=False
    model,signature=get_model("pretrain" if role=="structure" else "common")
    if role=="structure":
        structural(model)
    else:
        development=plan["mayo_development"][part::2]
        assert set(development).isdisjoint(plan["mayo_locked"]+plan["mayo_train"])
        for c in development:
            mayo(model,signature,c)
        save(EXP/"admin"/f"mayo_pred{part}.json",dict(cases=development,arms=list(EVAL_ARMS),weights=signature))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("role",choices=("structure","mayo"))
    p.add_argument("--part",type=int,choices=(0,1),default=0)
    a=p.parse_args()
    run(a.role,a.part)

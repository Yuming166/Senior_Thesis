"""Matched fidelity and feedback adapters, plus detector-only domain transfer."""
from collections import defaultdict
from pathlib import Path
import math
import numpy as np
import nibabel as nib
import torch
import torch.nn.functional as F

from study import (ROOT, BASE, MECHANISM, LD, RD, LIVER, TRAIN_CASES, HELD_CASES,
                   EXCLUDED, SEED, THRESHOLD, arm_volume, digest, dump, read, save, table)
from observer import REGION, DomainHead, atlas_input, atlas_mask, frozen_network, soft_peak
import sys
sys.path.insert(0,str(MECHANISM/"training"))
from train import Correction, core

STEPS=360
DOMAIN_STEPS=360
FREQUENCY=3
ROI_WEIGHT=0.08
NEGATIVE_WEIGHT=0.04
TILE_MM=64
Z_HALF=8
CUTOFF=math.log(THRESHOLD/(1-THRESHOLD))
SOURCE_PATCHES=MECHANISM/"training/patches"


def reference_locations(case):
    """Return only training-patient locations in native axial coordinates."""
    assert case in TRAIN_CASES
    geo=read(LD/(case+".json"))
    return [{**r,"native_z":int(np.argmin(np.abs(np.asarray(geo["z_mm"])-float(r["z_mm"]))))}
            for r in table(BASE/"blind-astra-v1/results/reference.csv") if r["case"]==case]


def load_bank():
    bank=defaultdict(list)
    provenance={}
    for case in TRAIN_CASES:
        fd_path=arm_volume(case,"founddiff")
        assert digest(fd_path)==read(fd_path.with_suffix(".json"))["sha256"]
        patch_path=SOURCE_PATCHES/(case+".npz")
        assert digest(patch_path)==read(patch_path.with_suffix(".json"))["sha256"]
        with np.load(patch_path,allow_pickle=False) as ar:
            labels,positions=ar["category"],ar["coordinates"]
            side=ar["raw"].shape[-1]
        imgs={k:nib.load(p) for k,p in {"raw":LD/(case+".nii"),"fd":fd_path,
                "ref":RD/(case+".nii"),"liver":LIVER/(case+".nii.gz"),
                "vessel":BASE/"detectors-v1/runs/liver_vessels"/(case+".nii.gz")}.items()}
        ref_img=imgs["raw"]
        assert all(v.shape==ref_img.shape and np.allclose(v.affine,ref_img.affine,atol=1e-4)
                   for v in imgs.values())
        ax=nib.aff2axcodes(ref_img.affine)
        assert ax==("L","P","S"),ax
        vols = {k:np.asanyarray(v.dataobj) for k,v in imgs.items()}
        locs=reference_locations(case)
        sx,sy,sz=[float(v) for v in ref_img.header.get_zooms()]
        tile=2*round(TILE_MM/(sx+sy))
        assert side <= tile and (tile-side)%2==0 and abs(sz-2)<0.02
        for stratum,(x,y,z) in zip(labels,positions,strict=True):
            x,y,z = int(x),int(y),int(z)
            h=tile//2
            if not(h<=x<ref_img.shape[0]-h and h<=y<ref_img.shape[1]-h and Z_HALF<=z<ref_img.shape[-1]-Z_HALF):
                continue
            sub=(slice(x-h,x+h),slice(y-h,y+h),slice(z-Z_HALF,z+Z_HALF+1))
            get=lambda v:np.ascontiguousarray(np.moveaxis(vols[v][sub],2,0))
            item={k:get(k).astype(np.float32) for k in ("raw","fd","ref")}
            liver=get("liver")>0
            vessel=get("vessel")==1
            xx,yy=np.ogrid[x-h:x+h,y-h:y+h]
            zz=np.arange(z-Z_HALF,z+Z_HALF+1)
            known=np.zeros_like(liver)
            mask=np.zeros_like(liver)
            for r in locs:
                dis=np.hypot((xx-float(r["x"]))*sx,(yy-float(r["y"]))*sy)
                r_mm=float(r["radius"])*np.sqrt(sx*sy)
                dz=np.abs(zz-r["native_z"])*sz
                known |= (dz[:,None,None] <= 8)&(dis[None] <= r_mm+4)
                if stratum=="lesion_region":
                    # Soft annotation region. Reader is never optimized on a fabricated voxel contour.
                    mask |= (dz[:,None,None] <= 3)&(dis[None] <= min(8,max(2.5,0.65*r_mm)))
            if stratum!="lesion_region":
                in_plane=np.hypot((xx-x)*sx,(yy-y)*sy) < 9
                mask=(np.abs(zz-z)[:,None,None]*sz<=3)&in_plane[None]&liver&~known
            off=(tile-side)//2
            inner=(slice(off,off+side),slice(off,off+side))
            # Write only the central ~35 mm where the 2D patch has real context on all sides.
            box=(slice(Z_HALF-1,Z_HALF+2),slice(off+12,off+side-12),slice(off+12,off+side-12))
            support=np.zeros_like(mask)
            support[box]=True
            mask &= support
            if mask.sum()<12:
                continue
            item.update(case=case,stratum=stratum,side=side,off=off,liver=liver,
                        vessel=vessel,lesion=known,mask=mask,xyz=(x,y,z))
            bank[stratum].append(item)
        provenance[case]={"founddiff_sha256":digest(fd_path),"patch_bank_sha256":digest(patch_path)}
    assert set(bank)=={"lesion_region","normal_liver","vessel"}
    return dict(bank),provenance


def input_case(item,device):
    return {key:torch.from_numpy(item[key]).unsqueeze(0).to(device) for key in
            ("raw","fd","ref","liver","vessel","lesion","mask")}


def central(ctx,item,field,z_slice):
    o,s=item["off"],item["side"]
    return ctx[field][:,z_slice,o:o+s,o:o+s]


def splice(base, replacement, item):
    """Only the corrected central three layers and patch interior reach the observer."""
    o,s=item["off"],item["side"]
    t=base.shape[-1]
    raw_core=central({"v":base},item,"v",slice(Z_HALF-1,Z_HALF+2))
    delta=core(replacement-raw_core)
    d=o+12
    ramps=torch.arange(delta.shape[-1],device=base.device)
    # Identical three-pixel simulated overlap taper for teacher and trainable arms.
    edge=(torch.minimum(ramps+1,len(ramps)-ramps)/3).clamp(0,1).to(base)
    delta=delta*edge[None,None,:,None]*edge[None,None,None,:]
    return base + F.pad(delta,(d,t-(o+s-12),d,t-(o+s-12),Z_HALF-1,Z_HALF-1))


def fidelity_loss(y,ctx,item):
    z=slice(Z_HALF-1,Z_HALF+2)
    target=central(ctx,item,"ref",z)
    err=core(y-target)/100
    w=0.25+0.75*core(central(ctx,item,"liver",z))+2*core(central(ctx,item,"lesion",z))       +0.75*core(central(ctx,item,"vessel",z))
    err_xy=(err.diff(dim=-1).abs().mean()+err.diff(dim=-2).abs().mean())/2
    ew=0.5*(w[:,1:]+w[:,:-1])
    return (w*err.abs()).sum()/w.sum() + 0.25*(ew*err.diff(dim=1).abs()).sum()/ew.sum() + 0.12*err_xy


@torch.inference_mode()
def teacher_bank(net,bank,device):
    for group, items in bank.items():
        for item in items:
            ctx=input_case(item,device)
            mask=atlas_mask(ctx["mask"])
            if int(mask.sum())<8:
                item["skip"]=True
                continue
            base=net(atlas_input(ctx["fd"])).float()
            y=central(ctx,item,"ref",slice(Z_HALF-1,Z_HALF+2))
            ref=net(atlas_input(splice(ctx["fd"],y,item))).float()
            ps=soft_peak(base[:,REGION],mask).item()
            qs=soft_peak(ref[:,REGION],mask).item()
            sample=base.permute(0,2,3,4,1)[mask]
            if len(sample)>1600:
                sample=sample[::math.ceil(len(sample)/1600)]
            item.update(base_peak=ps,routine_peak=qs,features=sample.cpu().numpy())
        print(group,"prepared",sum(not x.get("skip",False) for x in items),flush=True)


def choose_training(bank):
    return {g:[q for q in items if not q.get("skip",False)] for g,items in bank.items()}


def fit_domain(bank,device):
    model=DomainHead().to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=0.012,weight_decay=0.02)
    seed=np.random.default_rng(SEED+1)
    trace=[]
    groups=list(bank)
    for step in range(1,DOMAIN_STEPS+1):
        group=groups[(step-1)%len(groups)]
        q=bank[group][seed.integers(len(bank[group]))]
        x=torch.from_numpy(q["features"]).to(device)
        y=model(x)
        peak=torch.topk(y,min(len(y), max(8,min(64,len(y)//6)))).values.mean()
        # Same annotated versus normal/vessel split. This arm changes only the detector logits.
        label=1.0 if group=="lesion_region" else 0.0
        value=F.binary_cross_entropy_with_logits(peak,torch.full_like(peak,label))
        value += 0.035*(y-x[:,REGION]).square().mean()
        optimizer.zero_grad(set_to_none=True)
        value.backward()
        optimizer.step()
        if step%90==0:
            trace.append(dict(step=step,stratum=group,loss=float(value.detach()),mean_update=float((y-x[:,REGION]).mean().detach())))
    return model,trace


def observer_loss(net,y,ctx,item):
    obs=net(atlas_input(splice(ctx["fd"],y,item)))[:,REGION].float()
    peak=soft_peak(obs,atlas_mask(ctx["mask"]))
    base=float(item["base_peak"])
    target=float(item["routine_peak"])
    if item["stratum"]=="lesion_region":
        # Use the registered routine response when it actually provides stronger evidence.
        if target <= base + 0.25:
            return peak,0.02*F.relu(peak-max(base,target)).square()
        deficit=F.relu(torch.as_tensor(target,device=peak.device)-peak)
        return peak,ROI_WEIGHT * F.smooth_l1_loss(deficit,torch.zeros_like(deficit),beta=1.0)
    cap=max(min(target,base+0.20),CUTOFF-0.8)
    return peak,NEGATIVE_WEIGHT*(F.softplus(peak-cap)-F.softplus(torch.as_tensor(base-cap,device=peak.device))).clamp_min(0)


def main():
    device=torch.device("cuda")
    torch.set_num_threads(5)
    torch.manual_seed(SEED)
    torch.backends.cudnn.benchmark=False
    assert not set(TRAIN_CASES)&set(HELD_CASES+EXCLUDED)
    assert len(HELD_CASES)==2
    bank,provenance=load_bank()
    net=frozen_network(device)
    teacher_bank(net,bank,device)
    bank=choose_training(bank)
    counts={g:len(q) for g,q in bank.items()}
    aided=sum(x["routine_peak"]>x["base_peak"]+0.25 for x in bank["lesion_region"])
    dump(ROOT/"admin/training_plan.json",{
        "train":list(TRAIN_CASES),"heldout":list(HELD_CASES),"excluded":list(EXCLUDED),
        "train_steps":STEPS,"domain_steps":DOMAIN_STEPS,"atlas_input_shape_zyx":[32,64,64],
        "observer_small_tile_approximation":True,"observer_weight":ROI_WEIGHT,"negative_weight":NEGATIVE_WEIGHT,
        "feedback_every_n_steps":FREQUENCY,"train_sample_counts":counts,"teacher_supported_lesion_patches":aided,
        "provenance":provenance})
    teacher_rows=[dict(stratum=g,case=q["case"],x=q["xyz"][0],y=q["xyz"][1],z=q["xyz"][2],
                       founddiff_peak=q["base_peak"],routine_local_peak=q["routine_peak"])
                  for g,items in bank.items() for q in items]
    save(ROOT/"results/training_observer.csv",teacher_rows)
    head,trace=fit_domain(bank,device)
    save(ROOT/"results/domain_training.csv",trace)
    variants={name:Correction().to(device) for name in ("fidelity","detection_sft")}
    variants["detection_sft"].load_state_dict(variants["fidelity"].state_dict(),strict=True)
    opt={name:torch.optim.AdamW(m.parameters(),lr=0.0005,weight_decay=0.0001) for name,m in variants.items()}
    sched={name:torch.optim.lr_scheduler.CosineAnnealingLR(o,T_max=STEPS,eta_min=0.00008) for name,o in opt.items()}
    groups=("lesion_region","normal_liver","vessel")
    rng=np.random.default_rng(SEED)
    rows=[]
    for step in range(1,STEPS+1):
        g=groups[(step-1)%3]
        item=bank[g][rng.integers(len(bank[g]))]
        ctx=input_case(item,device)
        zz=slice(Z_HALF-2,Z_HALF+3)
        raw=central(ctx,item,"raw",zz)
        fd=central(ctx,item,"fd",zz)
        for name, model in variants.items():
            opt[name].zero_grad(set_to_none=True)
            y=model(raw,fd)
            stable=fidelity_loss(y,ctx,item)
            use_obs=name=="detection_sft" and ((step-1)//3)%FREQUENCY==0
            peak, det=(None,torch.zeros_like(stable))
            if use_obs:
                peak,det=observer_loss(net,y,ctx,item)
            objective=stable+det
            assert torch.isfinite(objective)
            objective.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),3.0)
            opt[name].step()
            sched[name].step()
            rows.append(dict(step=step,arm=name,stratum=g,case=item["case"],fidelity=float(stable.detach()),
                             observer_loss=float(det.detach()),observer_peak=float(peak.detach()) if peak is not None else ""))
        if step%90==0:
            print("step",step,flush=True)
    assert not any(p.grad is not None for p in net.parameters())
    save(ROOT/"results/sft_training.csv",rows)
    checkpoints={}
    for name,model in {**variants,"domain_adapter":head}.items():
        dst=ROOT/"admin"/f"{name}.pt"
        stage=dst.with_suffix(".part")
        torch.save({"state":model.cpu().state_dict(),"train":list(TRAIN_CASES),"heldout":list(HELD_CASES),"arm":name},stage)
        stage.replace(dst)
        checkpoints[name]=digest(dst)
    dump(ROOT/"admin/training_complete.json",{"checkpoints":checkpoints,"atlas_parameters_frozen":True})


if __name__=="__main__":
    main()

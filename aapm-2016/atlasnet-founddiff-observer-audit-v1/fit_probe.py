"""Replay real training exposure and fit a small, fixed training-only panel."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
import sys

import nibabel as nib
import numpy as np
import torch

ROOT=Path(__file__).resolve().parent
SFT=ROOT.parent/"atlasnet-founddiff-detection-sft-v1"
sys.path.insert(0,str(SFT))
import fit as prior
from study import BASE, TRAIN_CASES, LD, SEED, digest, dump, read, save, table
from restore_volumes import save_native

OUT=ROOT/"fit"
GROUPS=("lesion_region","normal_liver","vessel")
BUDGET_WARM=240
BUDGET_MAIN=480
STEP_CHECK=80


def load_stamped_bank():
    bank,_=prior.load_bank()
    history=table(SFT/"results/training_observer.csv")
    refs={case:prior.reference_locations(case) for case in TRAIN_CASES}
    history_index={(r["stratum"],r["case"],int(r["x"]),int(r["y"]),int(r["z"])):r for r in history}
    observed=defaultdict(list)
    for group,items in bank.items():
        for p in items:
            q=history_index.get((group,p["case"],*p["xyz"]))
            if q is None:
                continue
            p.update(base_peak=float(q["founddiff_peak"]),routine_peak=float(q["routine_local_peak"]))
            if group=="lesion_region":
                x,y,z=p["xyz"]
                candidates=sorted(refs[p["case"]],key=lambda a:((float(a["x"])-x)**2*
                    float(a["sx"])**2+(float(a["y"])-y)**2*float(a["sy"])**2+((a["native_z"]-z)*2)**2,a["lesion"]))
                assert candidates
                p.update(lesion_id=candidates[0]["lesion"],diagnosis=candidates[0]["diagnosis"])
            else:
                p.update(lesion_id="",diagnosis="")
            p["item_id"]=f"{group}/{p['case']}/"+"/".join(map(str,p["xyz"]))
            observed[group].append(p)
    assert {g:len(q) for g,q in observed.items()}==read(SFT/"admin/training_plan.json")["train_sample_counts"]
    exact=[(p["item_id"],p["case"]) for g in bank for p in observed[g]]
    assert len(exact)==len(history)==len(set(k for k,_ in exact))
    return observed,refs


def replay(bank,refs):
    original=table(SFT/"results/sft_training.csv")
    logs=[r for r in original if r["arm"]=="detection_sft"]
    assert len(logs)==360
    rng=np.random.default_rng(SEED)
    seen=Counter()
    observed=Counter()
    active=Counter()
    promotion=Counter()
    per_update=[]
    for step,row in enumerate(logs,1):
        group=GROUPS[(step-1)%3]
        p=bank[group][rng.integers(len(bank[group]))]
        assert (int(row["step"]),row["stratum"],row["case"])==(step,group,p["case"])
        seen[p["item_id"]]+=1
        observed[p["item_id"]]+=bool(row["observer_peak"])
        active[p["item_id"]]+=float(row["observer_loss"])>0
        positive_push=group=="lesion_region" and p["routine_peak"]>p["base_peak"]+0.25 and float(row["observer_loss"])>0
        promotion[p["item_id"]]+=positive_push
        per_update.append(dict(step=step,case=p["case"],stratum=group,lesion=p["lesion_id"],
                               patch=p["item_id"],continuous_feedback=int(bool(row["observer_peak"])),
                               active_feedback=int(float(row["observer_loss"])>0),
                               reference_supported_positive_push=int(positive_push)))
    patch_rows=[]
    for group,pool in bank.items():
        for p in pool:
            ident=p["item_id"]
            patch_rows.append(dict(case=p["case"],stratum=group,patch=ident,lesion=p["lesion_id"],diagnosis=p["diagnosis"],
                                   x=p["xyz"][0],y=p["xyz"][1],z=p["xyz"][2],
                                   routine_minus_founddiff_logit=p["routine_peak"]-p["base_peak"],
                                   selected_updates=seen[ident],observer_updates=observed[ident],active_feedback=active[ident],
                                   reference_supported_positive_push=promotion[ident]))
    lesions=[]
    for case,ann in refs.items():
        for ref in ann:
            x=[u for u in patch_rows if u["lesion"]==ref["lesion"]]
            lesions.append(dict(case=case,lesion=ref["lesion"],diagnosis=ref["diagnosis"],patches=len(x),
                routine_stronger_patches=sum(u["routine_minus_founddiff_logit"]>0.25 for u in x),
                selected_updates=sum(u["selected_updates"] for u in x),observer_updates=sum(u["observer_updates"] for u in x),
                active_feedback=sum(u["active_feedback"] for u in x),
                reference_supported_positive_push=sum(u["reference_supported_positive_push"] for u in x)))
    save(ROOT/"results/实际训练采样.csv",per_update)
    save(ROOT/"results/训练块覆盖.csv",patch_rows)
    save(ROOT/"results/独立病灶训练覆盖.csv",lesions)
    return lesions


def pick(bank):
    order=sorted((q for q in bank["lesion_region"] if q["diagnosis"]=="Cancer (metastasis)" and q["routine_peak"]>q["base_peak"]+0.25),
                 key=lambda q:(-(q["routine_peak"]-q["base_peak"]),q["item_id"]))
    assert order
    positive=[order[0],next(q for q in order if q["case"]!=order[0]["case"])]
    def distance(a,b):
        sa=nib.load(LD/(a["case"]+".nii")).header.get_zooms()
        return np.linalg.norm((np.asarray(a["xyz"])-b["xyz"])*sa)
    # Both negative probes come from the same archived normal control.
    for nid in ("L109","L333"):
        vessels=sorted([p for p in bank["vessel"] if p["case"]==nid],key=lambda p:(-p["base_peak"],p["item_id"]))
        normal=sorted([p for p in bank["normal_liver"] if p["case"]==nid],key=lambda p:(-p["base_peak"],p["item_id"]))
        for v in vessels:
            for n in normal:
                separate=abs(v["xyz"][2]-n["xyz"][2])>2 or distance(v,n)>48
                if separate:
                    return positive+[v,n]
    raise RuntimeError("No separated negative-control probes")


def as_tensor(item,device):
    return prior.input_case(item,device)


def compose_input(ctx,item):
    z=slice(prior.Z_HALF-2,prior.Z_HALF+3)
    return prior.central(ctx,item,"raw",z),prior.central(ctx,item,"fd",z)


def observer_all(net,y,ctx,item):
    return prior.soft_peak(net(prior.atlas_input(prior.splice(ctx["fd"],y,item)))[:,prior.REGION].float(),
                           prior.atlas_mask(ctx["mask"]))


@torch.inference_mode()
def check_panel(model,net,panel,states,branch,step):
    rows=[]
    for item,ctx in zip(panel,states,strict=True):
        raw,fd=compose_input(ctx,item)
        y=model(raw,fd)
        out=prior.core(y)
        target=prior.core(prior.central(ctx,item,"ref",slice(prior.Z_HALF-1,prior.Z_HALF+2)))
        err=out-target
        change=(out-prior.core(fd[:,1:4])).abs()
        rows.append(dict(arm=branch,step=step,patch=item["item_id"],case=item["case"],stratum=item["stratum"],
             lesion=item["lesion_id"],fidelity=float(prior.fidelity_loss(y,ctx,item)),
             hu_mae=float(err.abs().mean()),edge_mae=float((err.diff(dim=-1).abs().mean()+err.diff(dim=-2).abs().mean())/2),
             z_mae=float(err.diff(dim=1).abs().mean()),change_mae=float(change.mean()),
             change_p95=float(torch.quantile(change.flatten(),0.95)),
             near_limit_fraction=float((change>59).float().mean()),max_change=float(change.max()),
             small_proxy_logit=float(observer_all(net,y,ctx,item))))
    return rows


def norm_for(loss,params):
    g=torch.autograd.grad(loss,params,retain_graph=True,allow_unused=True)
    return float(torch.sqrt(sum(v.detach().float().square().sum() for v in g if v is not None)))


def optimization(net,panel,states,models,metrics,grad_rows,updates):
    step_records=[]
    for phase,budget in (("warmup",BUDGET_WARM),("compare",BUDGET_MAIN)):
        chosen={"warmup":models["fidelity"]} if phase=="warmup" else models
        if phase=="compare":
            models["task"].load_state_dict(models["fidelity"].state_dict(),strict=True)
        opts={name:torch.optim.AdamW(model.parameters(),lr=7e-4,weight_decay=1e-4) for name,model in chosen.items()}
        checkpoints=defaultdict(list)
        offsets=0 if phase=="warmup" else BUDGET_WARM
        for step in range(1,budget+1):
            i=(step-1)%len(panel)
            item,ctx=panel[i],states[i]
            a,f=compose_input(ctx,item)
            for branch,model in chosen.items():
                opt=opts[branch]
                opt.zero_grad(set_to_none=True)
                y=model(a,f)
                hu=prior.fidelity_loss(y,ctx,item)
                if branch=="task":
                    peak,det=prior.observer_loss(net,y,ctx,item)
                else:
                    peak,det=None,None
                objective=hu+det if det is not None else hu
                if step%40 in range(1,len(panel)+1):
                    params=tuple(model.parameters())
                    n_hu=norm_for(hu,params)
                    n_det=norm_for(det,params) if det is not None else 0.0
                    in_grad=torch.autograd.grad(det,y,retain_graph=True)[0].detach().norm().item() if det is not None else 0.0
                    grad_rows.append(dict(arm=branch,step=offsets+step,patch=item["item_id"],stratum=item["stratum"],
                        fidelity_grad=n_hu,weighted_task_grad=n_det,input_grad=float(in_grad),
                        grad_ratio=n_det/n_hu if n_hu else ""))
                assert torch.isfinite(objective)
                objective.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),3.0)
                opt.step()
                updates.append(dict(arm=branch,step=offsets+step,patch=item["item_id"],stratum=item["stratum"],
                    fidelity=float(hu.detach()),weighted_task=float(det.detach()) if det is not None else "",
                    observer_logit=float(peak.detach()) if peak is not None else ""))
            if step%STEP_CHECK==0:
                for branch,model in chosen.items():
                    scores=check_panel(model,net,panel,states,branch,offsets+step)
                    metrics.extend(scores)
                    checkpoints[branch].append(float(np.mean([r["fidelity"] for r in scores])))
                if phase=="compare" and step>=320 and all(
                    max(abs(h[-i]-h[-i-1])/max(h[-i-1],1e-8) for i in (1,2)) < 0.005 for h in checkpoints.values()):
                    break
        step_records.append((phase,step))
    assert not any(x.grad is not None for x in net.parameters())
    assert any(r["input_grad"]>0 for r in grad_rows)
    return dict(step_records)


@torch.inference_mode()
def publish(models,panel,states):
    arm_outputs={}
    for name,model in models.items():
        arm="routine_core" if name=="routine_core" else "fit_"+name
        out=ROOT/"inputs"/arm
        out.mkdir(parents=True,exist_ok=True)
        written={}
        for case in sorted({p["case"] for p in panel}):
            source=ROOT/"inputs/founddiff"/(case+".nii")
            native=nib.load(source)
            old=native.get_fdata(dtype=np.float32)
            vol=old.copy()
            audit=np.zeros(old.shape,bool)
            for p,ctx in zip(panel,states,strict=True):
                if p["case"]!=case:
                    continue
                x,y,z=p["xyz"]
                center=prior.Z_HALF
                a,f=compose_input(ctx,p)
                replacement=prior.central(ctx,p,"ref",slice(center-1,center+2)) if model is None else model(a,f)
                enhanced=prior.splice(ctx["fd"],replacement,p)[0].cpu().numpy()
                actual=enhanced[center-1:center+2]
                width=p["fd"].shape[-1]//2
                target=(slice(x-width,x+width),slice(y-width,y+width),slice(z-1,z+2))
                packed=np.moveaxis(actual,0,-1)
                changed=packed!=old[target]
                assert not (audit[target]&changed).any()
                vol[target][changed]=packed[changed]
                audit[target] |= changed
            assert np.array_equal(vol[~audit],old[~audit])
            assert audit.any()
            path=out/(case+".nii")
            save_native(vol,native,path)
            dump(path.with_suffix(".json"),dict(case=case,arm=arm,sha256=digest(path),source_founddiff=digest(source),
                         changed_voxels=int(audit.sum()),only_central_three_layers_per_probe=True,coordinate_based_training_probe=True))
            written[case]=digest(path)
        arm_outputs[arm]=written
    return arm_outputs


def main():
    torch.set_num_threads(5)
    torch.manual_seed(SEED+33)
    ap=argparse.ArgumentParser()
    ap.add_argument("--coverage-only",action="store_true")
    args=ap.parse_args()
    bank,refs=load_stamped_bank()
    replay(bank,refs)
    if args.coverage_only:
        return
    panel=pick(bank)
    device=torch.device("cuda")
    net=prior.frozen_network(device)
    states=[as_tensor(q,device) for q in panel]
    compact=[{k:q[k] for k in ("item_id","case","stratum","xyz","lesion_id","diagnosis","base_peak","routine_peak")} for q in panel]
    assert not ({p["case"] for p in panel}&{"L096","L192","L205","L554","L581","L291","L506"})
    dump(OUT/"plan.json",{"cases":sorted({p["case"] for p in panel}),"patches":compact,
         "warmup_max":BUDGET_WARM,"comparison_max":BUDGET_MAIN,
         "early_stop_rule":"300+ comparison updates and two successive relative fidelity changes below 0.5% in both arms",
         "original_sft_weighted_feedback":True})
    starts=np.stack([q["xyz"] for q in panel])
    for i,item in enumerate(panel):
        np.savez_compressed(OUT/f"mask-{i}.npz",mask=item["mask"],xyz=starts[i])
    models={name:prior.Correction().to(device) for name in ("fidelity","task")}
    metrics=check_panel(models["fidelity"],net,panel,states,"founddiff",0)
    grad_rows=[]
    updates=[]
    schedules=optimization(net,panel,states,models,metrics,grad_rows,updates)
    for arm,m in models.items():
        torch.save({"state":m.state_dict(),"arm":arm},OUT/(arm+".pt"))
    save(ROOT/"results/少病例拟合检查点.csv",metrics)
    save(ROOT/"results/梯度核验.csv",grad_rows)
    save(ROOT/"results/少病例训练更新.csv",updates)
    files=publish(models,panel,states)
    dump(OUT/"complete.json",dict(schedules=schedules,images=files))
    print("finished",schedules,[q["item_id"] for q in panel],flush=True)


if __name__=="__main__":
    main()

"""Train the common fidelity, recovery, retention, and combined arms."""
import argparse
from collections import defaultdict, deque
from itertools import count, islice
from pathlib import Path
from time import monotonic

import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F

from aligned import AlignedObserver, pooled
from multi_common import CHECKPOINTS, EXP, SEED, STEPS, protocol
from official_roi import predictor, preprocess
from shared_common import read, save, sha, write_rows
from shared_score import source
from shared_train import fidelity
from verify import prior


FACTORS = {"A": (), "B": ("R",), "C": ("K",), "D": ("R","K")}
ORDINARY = ("parenchyma", "edge", "vessel_like")


def schedule(cards, seed):
    children=defaultdict(list)
    for row in cards:
        children[row["role"], row["case"]].append(row["lesion"])
    rng=np.random.default_rng(seed)
    rotations={}
    remaining={}
    for kind in ("R","K","other",*ORDINARY):
        cases=sorted(case for role,case in children if role==kind)
        assert cases
        for marked in ((False,True) if kind in ("R","K") else (False,)):
            rotations[kind,marked]=deque(rng.permutation(cases))
            for c in cases:
                remaining[kind,marked,c]=deque(rng.permutation(children[kind,c]))
    ordinary=deque(ORDINARY)
    for block in count():
        pattern=[None]*40
        groups={"R":8,"K":8,"other":8,"ordinary":16}
        for i in range(0,40,8):
            role=("R","K")[(block*5+i//8)%2]
            pattern[i]=role
            groups[role]-=1
        nonscheduled=iter(rng.permutation([role for role,n in groups.items() for _ in range(n)]))
        for i,role in enumerate(pattern):
            task=role if role else ""
            if role is None:
                role=next(nonscheduled)
            if role=="ordinary":
                role=ordinary[0]
                ordinary.rotate(-1)
            cycle=rotations[role,bool(task)]
            case=cycle[0]
            cycle.rotate(-1)
            pool=remaining[role,bool(task),case]
            site=pool[0]
            pool.rotate(-1)
            yield (str(site),task)


def context(card,device):
    path=Path(card["path"])
    assert sha(path)==card["sha256"]
    with np.load(path,allow_pickle=False) as blob:
        vals={k:torch.from_numpy(np.ascontiguousarray(blob[k])[None]).to(device) for k in blob.files}
        vals.update(ref_core=vals["ref"][:,1:4],liver_core=vals["liver"][:,1:4],
                    lesion_core=vals["lesion"][:,1:4],
                    vessel_core=torch.zeros_like(vals["liver"][:,1:4]))
    return vals


def spatial_feedback(cards, ids, data, config):
    if not ids:
        return {}
    pred=predictor()
    processed={}
    responses={}
    for identifier in sorted(ids):
        card=cards[identifier]
        case=card["case"]
        if case not in processed:
            path,_=source(case,"founddiff","train")
            pre,props=preprocess(pred,path)
            processed[case]=(path,props,pre.shape[1:])
            del pre
        path,props,shape=processed[case]
        box=tuple(slice(*p) for p in card["edit_xyz"])
        x,y,z=(card[k] for k in "xyz")
        sx,sy,sz=(card["spacing_"+k] for k in "xyz")
        xx,yy=np.ogrid[box[0].start:box[0].stop,box[1].start:box[1].stop]
        rad=max(2.5,min(8.,.65*card["radius_pixels"]*min(sx,sy)))
        selected=np.hypot((xx-x)*sx,(yy-y)*sy)<=rad
        planes=np.abs(np.arange(box[2].start, box[2].stop)-z)*sz<=3.01
        mask=np.zeros(card["shape"],dtype=bool)
        mask[box]=selected[:,:,None]&planes
        obs=AlignedObserver(pred,path,props,shape,box,mask)
        device=pred.device
        old=prior.core(data[identifier]["fd"][:,1:4])
        nd=prior.core(data[identifier]["ref_core"])
        wx,wy=(torch.minimum(torch.arange(1,n+1,device=device),torch.arange(n,0,-1,device=device)).float().div(3).clamp(max=1)
               for n in old.shape[-2:])
        taper=wx[:,None]*wy[None,:]
        def ras(y):
            return y[0].transpose(-1,-2).flip((-2,-1)).contiguous()
        teacher=old+taper*(nd-old)
        with torch.no_grad():
            baseline=pooled(obs.forward(ras(old)))
            if card["role"]=="R":
                goal=pooled(obs.forward(ras(teacher)))
            else:
                goal=(baseline-.35).clamp(max=3.)
        responses[identifier]=(obs,old,taper,goal)
        print("target",identifier,card["role"],len(obs.tiles),float(baseline),float(goal),flush=True)
    return responses


def task_value(info, output):
    obs,old,taper,goal=info
    patch=old+(prior.core(output)-old)*taper
    value=pooled(obs.forward(patch[0].transpose(-1,-2).flip((-2,-1)).contiguous()))
    return value, F.smooth_l1_loss(F.relu(goal-value),value.new_zeros(()),beta=1.)


def save_checkpoint(name, model, opt, step, elapsed):
    target=EXP/"checkpoints"/f"{name}-{step}.pt"
    temp=target.with_suffix(".part")
    torch.save(dict(model=model.state_dict(),optimizer=opt.state_dict(),update=step,elapsed=elapsed),temp)
    temp.replace(target)
    return target


def run(name):
    config=protocol()
    cards=read(EXP/"admin/sampling_manifest.json")
    cards_by_id={c["lesion"]:c for c in cards}
    manifest_hash=sha(EXP/"admin/sampling_manifest.json")
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark=False
    torch.backends.cuda.matmul.allow_tf32=False
    torch.manual_seed(SEED)
    device=torch.device("cuda")
    model=prior.Correction().to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=.0005,weight_decay=.0001)
    samples={k:context(r,device) for k,r in cards_by_id.items()}
    queue=schedule(cards,SEED+1)
    steps=list(islice(queue,STEPS))
    scheduled={kind:defaultdict(int) for kind in ("R","K")}
    for key,kind in steps:
        if kind:
            scheduled[kind][cards_by_id[key]["case"]]+=1
    for kind,counts in scheduled.items():
        assert set(counts)=={c["case"] for c in cards if c["role"]==kind}
        assert max(counts.values())-min(counts.values())<=1

    def update(key, task_kind, obs):
        x=samples[key]
        opt.zero_grad(set_to_none=True)
        output=model(x["raw"],x["fd"])
        fid=fidelity(x,output)
        if task_kind:
            score,task=task_value(obs[key],output)
            loss=fid+config["weights"][task_kind]*task
            loss.backward()
            values=float(fid.detach()),float(task.detach()),float(score.detach())
        else:
            fid.backward()
            values=(torch.nan,0.,"")
        opt.step()
        return values

    elapsed=0.
    if name=="A_time":
        budgets={a:read(EXP/"admin"/f"{a}.json")["update_seconds"] for a in ("B","C","D")}
        largest=max(budgets.values())
        cp=torch.load(EXP/"checkpoints"/f"A-{STEPS}.pt",map_location=device,weights_only=True)
        model.load_state_dict(cp["model"])
        opt.load_state_dict(cp["optimizer"])
        step,elapsed=cp["update"],cp["elapsed"]
        while elapsed<largest:
            torch.cuda.synchronize()
            clock=monotonic()
            for key,_ in islice(queue,5):
                update(key,"",{})
                step+=1
            torch.cuda.synchronize()
            elapsed+=monotonic()-clock
            if step%2500==0:
                print(name,step,round(elapsed,2),largest,flush=True)
        weights=save_checkpoint(name,model,opt,step,elapsed)
        save(EXP/"admin"/f"{name}.json",dict(checkpoint=str(weights),sha256=sha(weights),requested=largest,
            all_task_arm_budgets=budgets,updates=step,update_seconds=elapsed,manifest_sha256=manifest_hash))
        return

    for key,_ in islice(schedule(cards,SEED+2),config["warmup"]):
        update(key,"",{})
    factors=FACTORS[name]
    observers=spatial_feedback(cards_by_id,{key for key,k in steps if k in factors},samples,config)
    initial=save_checkpoint(name,model,opt,0,0.)
    records=[]
    for step,(key,k) in enumerate(steps,1):
        active=k if k in factors else ""
        torch.cuda.synchronize()
        clock=monotonic()
        fid,task,score=update(key,active,observers)
        torch.cuda.synchronize()
        duration=monotonic()-clock
        elapsed+=duration
        records.append(dict(step=step,site=key,scheduled=k,active=active,task_loss=task,
                            task_score=score,task_goal=float(observers[key][-1]) if active else "",
                            paired_loss=fid if active else "",seconds=duration,total=elapsed))
        if active or step%40==0:
            print(name,step,key,active,task,round(elapsed,3),flush=True)
        if step in CHECKPOINTS:
            weights=save_checkpoint(name,model,opt,step,elapsed)
            write_rows(EXP/"results"/f"{name}_training.csv",records)
    save(EXP/"admin"/f"{name}.json",dict(checkpoint=str(weights),sha256=sha(weights),initial=str(initial),
        updates=STEPS,update_seconds=elapsed,scheduled_calls=sum(bool(r["active"]) for r in records),
        nonzero_calls=sum(r["task_loss"]>0 for r in records),manifest_sha256=manifest_hash))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("arm",choices=("A","B","C","D","A_time"))
    run(p.parse_args().arm)

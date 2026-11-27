"""Compare fidelity, unbounded aligned feedback, and norm-limited aligned feedback."""
import argparse
from copy import deepcopy
import csv
import json
import time

import nibabel as nib
import torch
import torch.nn.functional as F

from aligned import AlignedObserver, pooled
from branches import scope_edit
from cap_prepare import CAP, TARGETS, background, save_edit, sha, train_item, write_json
from official_roi import ROOT, predictor, preprocess
from verify import locate, load_edit, prior, prior_probe

WARMUP=3
STEPS=9
RATIO_CAP=1.0
ARMS=("fidelity","aligned","limited")


def constrained_update(y,fidelity,task,cap):
    fidelity_gradient,=torch.autograd.grad(fidelity,y)
    fidelity_norm=float(fidelity_gradient.norm())
    assert fidelity_norm>0
    active=task is not None and float(task.detach())>0
    task_gradient=torch.autograd.grad(task,y)[0] if active else torch.zeros_like(fidelity_gradient)
    task_norm=float(task_gradient.norm())
    multiplier=min(1.0,cap*fidelity_norm/task_norm) if task_norm else 1.0
    alignment=float((fidelity_gradient*task_gradient).sum())/(fidelity_norm*task_norm) if task_norm else 0.0
    y.backward(fidelity_gradient+multiplier*task_gradient)
    return dict(active=int(active),task_gradient_norm=task_norm,fidelity_gradient_norm=fidelity_norm,
                raw_ratio=task_norm/fidelity_norm,effective_ratio=multiplier*task_norm/fidelity_norm,
                gradient_cosine=alignment,task_multiplier=multiplier)


def endpoint(y,reference,observer,ctx,item,baseline_hu,ref_edit):
    edit=scope_edit(y,ctx,item)
    core=prior.core(y-reference)
    residual=edit-ref_edit
    return dict(logit=float(pooled(observer.forward(edit))),core_hu_mae=float(core.abs().mean()),
                tapered_hu_mae=float(residual.abs().mean()),
                edge_hu_mae=float((residual.diff(dim=1).abs().mean()+residual.diff(dim=2).abs().mean())/2),
                through_plane_hu_mae=float(residual.diff(dim=0).abs().mean()),
                actual_hu_change_mae=float((edit-baseline_hu).abs().mean()))


def save_csv(file,rows):
    with file.open("w",encoding="utf-8-sig",newline="") as f:
        out=csv.DictWriter(f,fieldnames=rows[0].keys())
        out.writeheader()
        out.writerows(rows)


def run(case):
    torch.set_num_threads(4)
    torch.manual_seed(prior_probe.SEED+33)
    torch.backends.cudnn.benchmark=False
    torch.backends.cuda.matmul.allow_tf32=False
    gate=json.loads((CAP/"admin"/(case+"_入组.json")).read_text())
    if not gate["eligible"]:
        print(case,"scope-matched reference failed to recover the selected lesion",flush=True)
        return
    assert gate["lesion"]==TARGETS[case]
    item=train_item(case)
    path=background(case)
    ct=nib.load(path)
    box,roi=locate(item,ct.shape)
    pred=predictor()
    baseline,props=preprocess(pred,path)
    reader=AlignedObserver(pred,path,props,baseline.shape[1:],box,roi)
    del baseline
    ctx=prior.input_case(item,pred.device)
    raw,fd=prior_probe.compose_input(ctx,item)
    reference=prior.central(ctx,item,"ref",slice(prior.Z_HALF-1,prior.Z_HALF+2))
    with torch.no_grad():
        baseline_hu=load_edit(path,box,pred.device)
        ref_edit=scope_edit(reference,ctx,item)
        ref_logit=pooled(reader.forward(ref_edit))
        base_logit=pooled(reader.forward(baseline_hu))
        assert ref_logit>base_logit
    write_json(CAP/"admin"/(case+"_梯度对照设置.json"),dict(case=case,lesion=TARGETS[case],patch=item["item_id"],
          warmup=WARMUP,updates_per_arm=STEPS,ratio_cap=RATIO_CAP,old_task_weight=0.08,
          reader_windows=len(reader.tiles),reader_mirrors=len(reader.mirrors),
          baseline_logit=float(base_logit),scope_matched_logit=float(ref_logit),
          same_init_and_optimizer_state=True,known_location_training_only=True))
    model=prior.Correction().to(pred.device)
    def optimizer(model):
        return torch.optim.AdamW(model.parameters(),lr=0.0005,weight_decay=0.0001)
    optim=optimizer(model)
    for _ in range(WARMUP):
        optim.zero_grad(set_to_none=True)
        prior.fidelity_loss(model(raw,fd),ctx,item).backward()
        optim.step()
    models={key:deepcopy(model) for key in ARMS}
    states={key:optimizer(m) for key,m in models.items()}
    for state in states.values():
        state.load_state_dict(deepcopy(optim.state_dict()))
    trajectory=[]
    updates=[]
    for step in range(1,STEPS+1):
        for arm,m in models.items():
            opt=states[arm]
            opt.zero_grad(set_to_none=True)
            tick=time.monotonic()
            y=m(raw,fd)
            fidelity=prior.fidelity_loss(y,ctx,item)
            if arm=="fidelity":
                score=None
                task=None
            else:
                score=pooled(reader.forward(scope_edit(y,ctx,item)))
                task=0.08*F.smooth_l1_loss(F.relu(ref_logit-score),torch.zeros_like(score),beta=1)
            grads=constrained_update(y,fidelity,task,RATIO_CAP if arm=="limited" else float("inf"))
            opt.step()
            updates.append(dict(case=case,arm=arm,step=step,fidelity=float(fidelity.detach()),response=float(score.detach()) if score is not None else "",
                           task=float(task.detach()) if task is not None else "",seconds=time.monotonic()-tick,**grads))
            print(case,arm,step,"active",grads["active"],"raw/effective",grads["raw_ratio"],grads["effective_ratio"],flush=True)
            if step in (3,6,STEPS):
                with torch.no_grad():
                    trajectory.append(dict(case=case,arm=arm,step=step,**endpoint(m(raw,fd),reference,reader,ctx,item,baseline_hu,ref_edit)))
    save_csv(CAP/"results"/(case+"_梯度更新.csv"),updates)
    save_csv(CAP/"results"/(case+"_保真与响应.csv"),trajectory)
    for arm,m in models.items():
        with torch.no_grad():
            save_edit(case,arm,item,scope_edit(m(raw,fd),ctx,item),source=path)
        state=CAP/"runs"/(case+"_"+arm+".pt")
        torch.save(m.state_dict(),state)
    print(case,"images ready",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("case",choices=TARGETS)
    run(parser.parse_args().case)

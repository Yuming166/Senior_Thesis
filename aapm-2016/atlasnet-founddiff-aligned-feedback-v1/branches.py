"""Three matched feedback branches on the existing known-location positive control."""
import argparse
from copy import deepcopy
import csv
import json
import time

import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F

from official_roi import ORIGINAL, ROOT, predictor, preprocess
from aligned import AlignedObserver, pooled
from verify import item_for, locate, load_edit, prior, prior_probe

WARM_STEPS=20
COMPARE_STEPS=3
LR=0.0005


def scope_edit(y,ctx,item):
    prepared=prior.splice(ctx["fd"],y,item)
    start=item["off"]+12
    stop=item["off"]+item["side"]-12
    return prepared[0,prior.Z_HALF-1:prior.Z_HALF+2,start:stop,start:stop].transpose(-1,-2).flip((-2,-1))


def save_json(path,obj):
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+"\n")


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--early",action="store_true",help="Verify active constraints after a shorter shared warmup")
    args=parser.parse_args()
    warm_steps=3 if args.early else WARM_STEPS
    name="三分支早期梯度试跑" if args.early else "三分支已知位置试跑"
    checkpoint_name="early" if args.early else "known"
    assert (ROOT/"results/正式窗口前向与梯度核验.json").is_file()
    torch.set_num_threads(4)
    torch.manual_seed(prior_probe.SEED+33)
    torch.backends.cudnn.benchmark=False
    torch.backends.cuda.matmul.allow_tf32=False
    case="L143"
    setup=json.loads((ORIGINAL/"fit/missed_plan.json").read_text())
    assert setup["case"]==case and setup["diagnosis"]=="Benign cyst"
    item=item_for(setup["patch"])
    files={arm:ORIGINAL/"inputs"/arm/(case+".nii") for arm in ("founddiff","routine_core")}
    info=nib.load(files["founddiff"])
    target,roi=locate(item,info.shape)
    pred=predictor()
    source,props=preprocess(pred,files["founddiff"])
    observer=AlignedObserver(pred,files["founddiff"],props,source.shape[1:],target,roi)
    del source
    ctx=prior.input_case(item,pred.device)
    raw,fd=prior_probe.compose_input(ctx,item)
    reference=prior.central(ctx,item,"ref",slice(prior.Z_HALF-1,prior.Z_HALF+2))
    with torch.no_grad():
        aligned_ref=pooled(observer.forward(load_edit(files["routine_core"],target,pred.device)))
        aligned_baseline=pooled(observer.forward(load_edit(files["founddiff"],target,pred.device)))
        legacy_ref=prior_probe.observer_all(observer.network,reference,ctx,item)
        support_file=load_edit(files["routine_core"],target,pred.device)
        torch.testing.assert_close(scope_edit(reference,ctx,item),support_file,rtol=0,atol=1e-5)
    absolute=json.loads((ORIGINAL/"admin/candidates_frozen.json").read_text())
    assert case in absolute
    assert float(aligned_ref-aligned_baseline)>0.25
    plan=dict(case=case,lesion=item["lesion_id"],roi=item["item_id"],role="recovery_positive_known_cyst",
              same_eligibility_for_B_C=True,warmup_steps=warm_steps,steps_per_arm=COMPARE_STEPS,
              paired_feedback_reference=float(aligned_ref),aligned_baseline=float(aligned_baseline),
              old_observer_reference=float(legacy_ref),taper="same for all arms",
              patient_grouping="previous train split, one training patient only",
              formal_variant_used_for_eligibility="scope-matched replacement formally found L143_2, FoundDiff did not")
    save_json(ROOT/"admin"/f"{name}设置.json",plan)
    models={}
    warm=prior.Correction().to(pred.device)
    optim=torch.optim.AdamW(warm.parameters(),lr=LR,weight_decay=0.0001)
    for _ in range(warm_steps):
        optim.zero_grad(set_to_none=True)
        prior.fidelity_loss(warm(raw,fd),ctx,item).backward()
        optim.step()
    for arm in ("A","B","C"):
        model=deepcopy(warm)
        optimizer=torch.optim.AdamW(model.parameters(),lr=LR,weight_decay=0.0001)
        optimizer.load_state_dict(deepcopy(optim.state_dict()))
        models[arm]=(model,optimizer)
    trace=[]
    for step in range(1,COMPARE_STEPS+1):
        for arm,(model,opt) in models.items():
            start=time.monotonic()
            opt.zero_grad(set_to_none=True)
            y=model(raw,fd)
            fidelity=prior.fidelity_loss(y,ctx,item)
            if arm=="B":
                response=prior_probe.observer_all(observer.network,y,ctx,item)
                ref=legacy_ref
            elif arm=="C":
                response=pooled(observer.forward(scope_edit(y,ctx,item)))
                ref=aligned_ref
            else:
                response=ref=None
            task=y.new_zeros(()) if response is None else 0.08*F.smooth_l1_loss(F.relu(ref-response),
                        torch.zeros_like(response),beta=1)
            active=float(task.detach())>0
            fidelity_gradient,=torch.autograd.grad(fidelity,y)
            task_gradient=torch.autograd.grad(task,y)[0] if active else torch.zeros_like(fidelity_gradient)
            fidelity_norm=float(fidelity_gradient.norm())
            task_norm=float(task_gradient.norm())
            y.backward(fidelity_gradient+task_gradient)
            opt.step()
            row=dict(arm=arm,step=step,eligible=arm in ("B","C"),feedback_calls=int(response is not None),
                     active=active,task_image_grad_l2=task_norm,fidelity_image_grad_l2=fidelity_norm,
                     task_to_fidelity_grad_ratio=task_norm/fidelity_norm,task=float(task.detach()),
                     response=float(response.detach()) if response is not None else None,
                     fidelity=float(fidelity.detach()),seconds=round(time.monotonic()-start,3))
            print(row,flush=True)
            trace.append(row)
    with (ROOT/"results"/f"{name}.csv").open("w",encoding="utf-8-sig",newline="") as file:
        writer=csv.DictWriter(file,fieldnames=trace[0])
        writer.writeheader()
        writer.writerows(trace)
    evals=[]
    with torch.no_grad():
        for arm,(model,_) in models.items():
            y=model(raw,fd)
            edit=scope_edit(y,ctx,item)
            eligible=prior.core(y-reference)
            current=dict(arm=arm,raw_aligned_logit=float(pooled(observer.forward(edit))),
                         old_small_logit=float(prior_probe.observer_all(observer.network,y,ctx,item)),
                         paired_hu_mae=float(eligible.abs().mean()))
            evals.append(current)
            torch.save(model.state_dict(),ROOT/"runs"/f"L143_{checkpoint_name}_branch_{arm}.pt")
    save_json(ROOT/"results"/f"{name}终点.json",evals)
    print(evals,flush=True)


if __name__=="__main__":
    main()

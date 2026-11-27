"""Generate fully held-out patient outputs for calibrating a low-dose-only selector."""
import argparse
from itertools import islice
from pathlib import Path
from time import monotonic

import nibabel as nib
import numpy as np
import torch

from multi_common import EXP as MULTI, SEED
from multi_train import context, schedule
from shared_blind import load_tiler
from shared_common import MODEL, OUT, cohorts, locate, read, save, sha
from shared_score import source
from shared_train import fidelity
from verify import prior


EXP=OUT/"selective"
FOLDS=(("L077","L299"),("L175","L273"),("L229","L057"),("L071","L210"),("L150","L203"))


def protocol():
    for name in ("admin","checkpoints","oof","logs","results","features","masks"):
        (EXP/name).mkdir(parents=True,exist_ok=True)
    manifest=MULTI/"admin/sampling_manifest.json"
    records=read(manifest)
    groups=cohorts()
    train={x["case"] for x in records}
    assert train=={c for f in FOLDS for c in f}
    assert train<=set(groups["train"])
    assert train.isdisjoint(groups["validation"]) and train.isdisjoint(groups["test"])
    meta=read(MULTI/"admin/A_time.json")
    plan=dict(folds=[list(f) for f in FOLDS],train=sorted(train),development=list(groups["validation"]),
        locked=list(groups["test"]),training_manifest=sha(manifest),full_model_sha256=meta["sha256"],
        updates=meta["updates"],warmup=10,selector="patient-cross-fit ridge on paired local HU benefit",
        patch="16 mm cells, 5 raw adjacent planes; soft taper only inside selected support",
        feature_input="original low dose only; derived liver mask restricts coverage",
        criteria="patient-balanced paired HU benefit; no development images or annotations for rule fit")
    f=EXP/"admin/protocol.json"
    if f.is_file():
        assert read(f)==plan
    else:
        save(f,plan)
    return records,plan


def train(fold, records, plan, device):
    excluded=set(FOLDS[fold])
    cards=[x for x in records if x["case"] not in excluded]
    train_cases=sorted({x["case"] for x in cards})
    assert len(train_cases)==8
    torch.manual_seed(SEED)
    model=prior.Correction().to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=.0005,weight_decay=.0001)
    data={q["lesion"]:context(q,device) for q in cards}
    weights=EXP/"checkpoints"/f"fold{fold}.pt"
    receipt=weights.with_suffix(".json")
    if receipt.is_file():
        meta=read(receipt)
        assert sha(weights)==meta["sha256"] and meta["excluded"]==sorted(excluded) and meta["train"]==train_cases
        model.load_state_dict(torch.load(weights,map_location=device,weights_only=True))
        return model.eval(),meta
    def update(k):
        d=data[k]
        opt.zero_grad(set_to_none=True)
        fidelity(d,model(d["raw"],d["fd"])).backward()
        opt.step()
    for k,_ in islice(schedule(cards,SEED+2),plan["warmup"]):
        update(k)
    torch.cuda.synchronize()
    start=monotonic()
    for step,(k,_) in enumerate(islice(schedule(cards,SEED+1),plan["updates"]),1):
        update(k)
        if step%5000==0:
            torch.cuda.synchronize()
            print("fold",fold,step,round(monotonic()-start,1),flush=True)
    torch.cuda.synchronize()
    pending=weights.with_suffix(".part")
    torch.save(model.state_dict(),pending)
    pending.replace(weights)
    meta=dict(fold=fold,excluded=sorted(excluded),train=train_cases,updates=plan["updates"],
              seconds=monotonic()-start,sha256=sha(weights))
    save(receipt,meta)
    return model.eval(),meta


def load_low(case, group, use_reference=False):
    folder=locate(case)
    raw=folder/"low.nii"
    fd,maps=source(case,"founddiff",group)
    c=read(fd.resolve().with_suffix(".json"))
    assert sha(raw)==c["ld_sha256"] and sha(fd)==c["sha256"]
    mask=maps/"segmentation.nii.gz"
    m=read(maps/"complete.json")
    assert m["source_sha256"]==c["sha256"] and m["outputs_sha256"][mask.name]==sha(mask)
    im,fi,ms=map(nib.load,(raw,fd,mask))
    assert all(q.shape==fi.shape and np.allclose(q.affine,fi.affine) for q in (im,ms))
    a=im.get_fdata(dtype=np.float32)
    b=fi.get_fdata(dtype=np.float32)
    liver=np.isin(np.asanyarray(ms.dataobj),read(MODEL/"dataset.json")["labels"]["liver"])
    if use_reference:
        path=folder/"routine.nii"
        assert sha(path)==read(folder/"pair_verified.json")["archive_sha256"]["routine"]
        h=nib.load(path)
        assert h.shape==fi.shape and np.allclose(h.affine,fi.affine)
        return a,b,liver,fi,h.get_fdata(dtype=np.float32)
    return a,b,liver,fi


@torch.inference_mode()
def correct(fold, model, meta, case, device):
    assert case in meta["excluded"] and case not in meta["train"]
    output=EXP/"oof"/(case+".nii")
    rec=output.with_suffix(".json")
    if rec.is_file():
        stamp=read(rec)
        assert stamp["weights"]==meta["sha256"] and sha(output)==stamp["sha256"]
        return
    raw,fd,liver,fi=load_low(case,"train")
    sx,sy=map(float,fi.header.get_zooms()[:2])
    side=24+2*round(32/(sx+sy))
    result,modified,n=load_tiler().batched_pass(raw,fd,liver,model,side,device)
    assert n==int(liver[:,:,1:-1].sum())
    hdr=fi.header.copy()
    hdr.set_data_dtype(np.float32)
    temp=output.with_suffix(".part.nii")
    nib.save(nib.Nifti1Image(result,fi.affine,hdr),temp)
    temp.replace(output)
    save(rec,dict(case=case,fold=fold,excluded=meta["excluded"],trained_on=meta["train"],
        weights=meta["sha256"],sha256=sha(output),modified=modified))
    print("fold",fold,"held-out output",case,modified,flush=True)


def run(indices):
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark=False
    torch.backends.cuda.matmul.allow_tf32=False
    records,plan=protocol()
    device=torch.device("cuda")
    for fold in indices:
        model,meta=train(fold,records,plan,device)
        for case in FOLDS[fold]:
            correct(fold,model,meta,case,device)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("fold",type=int,nargs="+",choices=range(len(FOLDS)))
    run(p.parse_args().fold)

"""Reproduce the prior HU-and-through-plane corrector on the same training patients."""
import sys
import numpy as np
import torch
from study import MECHANISM, ROOT, TRAIN_CASES, HELD_CASES, digest, dump
sys.path.insert(0,str(MECHANISM/"training"))
from train import Correction, load_cases, pack, loss, STRATA, STEPS, BATCH, SEED


def main():
    device=torch.device("cuda")
    torch.set_num_threads(4)
    torch.manual_seed(SEED)
    torch.backends.cudnn.benchmark=False
    bank=load_cases(TRAIN_CASES)
    model=Correction().to(device)
    train_opt=torch.optim.AdamW(model.parameters(),lr=5e-4,weight_decay=1e-4)
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(train_opt,T_max=STEPS,eta_min=8e-5)
    rng=np.random.default_rng(SEED)
    entries={p:{label:np.flatnonzero(d["category"]==label) for label in STRATA} for p,d in bank.items()}
    eligible={label:tuple(p for p in bank if entries[p][label].size) for label in STRATA}
    for step in range(1,STEPS+1):
        group=STRATA[(step-1)%len(STRATA)]
        patient=str(rng.choice(eligible[group]))
        flips=tuple(dim for dim in (-1,-2,1) if rng.integers(0,2))
        indices=rng.choice(entries[patient][group],BATCH,replace=True)
        data=pack(bank[patient],indices,device,flips)
        train_opt.zero_grad(set_to_none=True)
        value=loss(model(data["raw"],data["f"]),data,"balanced_hu_z")
        assert torch.isfinite(value)
        value.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),2.0)
        train_opt.step()
        schedule.step()
        if step%100==0:
            print("prior recipe",step,float(value.detach()),flush=True)
    path=ROOT/"admin/legacy.pt"
    stage=path.with_suffix(".part")
    torch.save(dict(state=model.cpu().state_dict(),arm="legacy",train=list(TRAIN_CASES),heldout=list(HELD_CASES),steps=STEPS),stage)
    stage.replace(path)
    dump(ROOT/"admin/legacy_complete.json",{"sha256":digest(path),"steps":STEPS,"training":list(TRAIN_CASES),
         "previous_training_recipe_sha256":digest(MECHANISM/"training/train.py")})


if __name__=="__main__":
    main()

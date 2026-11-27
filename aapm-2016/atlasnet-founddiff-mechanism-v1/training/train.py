"""Compare two losses for a small native-HU five-to-three slice residual corrector."""
from collections import defaultdict
import argparse

import numpy as np
import torch
from torch import nn

from data import OUT, PATCHES, TRAIN, VAL, DEV, BORDER, SEED, digest, dump, read
from common import save

STEPS = 500
BATCH = 10
STRATA = ("lesion_region", "normal_liver", "vessel")
LOSS_TYPES = ("paired_hu", "balanced_hu_z")


class Correction(nn.Module):
    """Fifteen channels in, three central correction planes out."""
    def __init__(self):
        super().__init__()
        self.stem = nn.Conv2d(15, 32, 3, padding=1)
        self.features = nn.ModuleList([
            nn.Sequential(nn.Conv2d(32,32,3,padding=d,dilation=d),nn.GroupNorm(4,32),nn.SiLU())
            for d in (1,2,4,2,1)
        ])
        self.output = nn.Conv2d(32,3,3,padding=1)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, raw, founddiff):
        x = torch.cat(((raw-50)/100,(founddiff-50)/100,(raw-founddiff)/100),dim=1)
        hidden = torch.nn.functional.silu(self.stem(x))
        for layer in self.features:
            hidden = hidden + layer(hidden)
        delta_hu = 60 * torch.tanh(self.output(hidden))
        return founddiff[:, 1:4] + delta_hu


def load_cases(cases):
    arrays = {}
    for case in cases:
        path = PATCHES/(case+".npz")
        assert digest(path)==read(path.with_suffix(".json"))["sha256"]
        with np.load(path,allow_pickle=False) as archive:
            arrays[case]={k:archive[k] for k in archive.files}
    return arrays


def core(x):
    return x[..., BORDER:-BORDER, BORDER:-BORDER]


def pack(case, indices, device, flips=()):
    fields = ("raw","f","target","liver","vessel","lesion")
    out = {key:torch.from_numpy(np.ascontiguousarray(case[key][indices])).to(device) for key in fields}
    if flips:
        out = {key: tensor.flip(flips) for key, tensor in out.items()}
    return out


def loss(predicted, data, name):
    err = core(predicted-data["target"]) / 100
    if name == "paired_hu":
        return err.abs().mean()
    liver, lesion, vessels = (core(data[k]) for k in ("liver","lesion","vessel"))
    w = 0.25 + 0.75*liver + 2.00*lesion + 0.75*vessels
    hu = (w * err.abs()).sum()/w.sum()
    z_error = (err[:,1:] - err[:,:-1]).abs()
    z_weight = (w[:,1:] + w[:,:-1])*0.5
    return hu + 0.25 * (z_weight*z_error).sum()/z_weight.sum()


@torch.inference_mode()
def measure(versions, validation, device, step):
    rows = []
    for patient, case in validation.items():
        batch = pack(case, slice(None), device)
        roi = core(batch["liver"])
        target = core(batch["target"])
        z_roi = roi[:,1:] & roi[:,:-1]
        for name, net in versions.items():
            if net is None:
                enhanced = batch["f"][:, 1:4]
            else:
                net.eval()
                enhanced = net(batch["raw"],batch["f"])
                net.train()
            err = core(enhanced) - target
            differ = (err[:,1:]-err[:,:-1]).abs()
            for stratum in STRATA:
                take = torch.from_numpy(case["category"]==stratum).to(device)
                if not take.any():
                    continue
                active = roi[take]
                mask = z_roi[take]
                assert active.any() and mask.any()
                if stratum=="lesion_region":
                    special = core(batch["lesion"])[take]
                elif stratum=="vessel":
                    special = core(batch["vessel"])[take]
                else:
                    special = active
                special = special & active
                rows.append(dict(patient=patient,variant=name,steps=step,stratum=stratum,
                                 patches=int(take.sum()),liver_mae_hu=float(err[take][active].abs().mean()),
                                 roi_mae_hu=float(err[take][special].abs().mean()) if special.any() else "",
                                 slice_difference_mae_hu=float(differ[take][mask].mean())))
    return rows


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--device",default="cuda",choices=("cpu","cuda"))
    args=ap.parse_args()
    device=torch.device(args.device)
    torch.set_num_threads(5)
    torch.manual_seed(SEED)
    torch.backends.cudnn.benchmark=False
    split = read(OUT/"split.json")
    assert (tuple(split["train"]),tuple(split["validation"]),tuple(split["mechanism_development_cases_withheld"]))==(TRAIN,VAL,DEV)
    train,valid=load_cases(TRAIN),load_cases(VAL)
    variants={name:Correction().to(device) for name in LOSS_TYPES}
    variants[LOSS_TYPES[1]].load_state_dict(variants[LOSS_TYPES[0]].state_dict())
    opt={k:torch.optim.AdamW(net.parameters(),lr=5e-4,weight_decay=1e-4) for k,net in variants.items()}
    states={k:torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=STEPS,eta_min=8e-5)
            for k,optimizer in opt.items()}
    variant_measure=dict(founddiff=None,**variants)
    metrics=measure(variant_measure,valid,device,0)
    for row in metrics:
        if row["variant"]!="founddiff":
            base=next(r for r in metrics if (r["variant"],r["stratum"],r["patient"])==
                      ("founddiff",row["stratum"],row["patient"]))
            assert row["liver_mae_hu"]==base["liver_mae_hu"]
    rng=np.random.default_rng(SEED)
    indexer={v:{s:np.flatnonzero(a["category"]==s) for s in STRATA} for v,a in train.items()}
    plans={s:tuple(v for v in train if indexer[v][s].size) for s in STRATA}
    dump(OUT/"plan.json", dict(steps=STEPS,seed=SEED,batch_size=BATCH,training=TRAIN,validation=VAL,
                              development_cases_excluded=DEV,network="five native input slices, three output slices",
                              patch_context="approximately 52 mm input, output core is 24 pixels smaller",
                              max_update_hu=60,loss_comparison=LOSS_TYPES,
                              sampling="choose strata equally, then uniform eligible patient, then patch",
                              atlasnet_loss=False,patches_sha256={v:read(PATCHES/f"{v}.json")["sha256"] for v in TRAIN+VAL}))
    totals=defaultdict(list)
    for step in range(1,STEPS+1):
        stratum=STRATA[(step-1)%len(STRATA)]
        patient=str(rng.choice(plans[stratum]))
        flips = tuple(dim for dim in (-1,-2,1) if rng.integers(0,2))
        indices = rng.choice(indexer[patient][stratum],BATCH,replace=True)
        data=pack(train[patient],indices,device,flips)
        for name,net in variants.items():
            optimizer=opt[name]
            optimizer.zero_grad(set_to_none=True)
            y=net(data["raw"],data["f"])
            value=loss(y,data,name)
            value.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),2.0)
            optimizer.step()
            states[name].step()
            totals[name].append(float(value.detach()))
        if step in (100,250,500):
            metrics.extend(measure(variant_measure,valid,device,step))
            save(OUT/"validation.csv",metrics)
            print("step",step,{k:float(np.mean(v[-50:])) for k,v in totals.items()},flush=True)
    for name,net in variants.items():
        path=OUT/(name+".pt")
        tmp=path.with_suffix(".part")
        torch.save(dict(state=net.cpu().state_dict(),variant=name,steps=STEPS),tmp)
        tmp.replace(path)
    dump(OUT/"complete.json",dict(steps=STEPS,validation_sha256=digest(OUT/"validation.csv"),
                                  checkpoints={v:digest(OUT/(v+".pt")) for v in LOSS_TYPES}))
    print("Completed both fixed-step checkpoints and held-out patch validation",flush=True)


if __name__=="__main__":
    main()

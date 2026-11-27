"""Training-only pilot with explicit output-space feasibility checks on both sites."""
import argparse

import torch
import torch.nn.functional as F

from aligned import pooled
from shared_common import OUT,protocol,save,sha,write_rows
from shared_train import TrainingRegion,structure,save_weights


MARGINS={"center_hu_mae":1.5,"background_hu_mae":.75,"z_hu_mae":.75}
GRID=(0.,.25,.5,.75,1.)


def written_image_structure(region,idx,proposed):
    base=region.data(idx)["fd"][:,1:4].clone()
    target=base[:,:,12:-12,12:-12]
    core=proposed[:,:,12:-12,12:-12]
    target.add_((core-target)*region.items[idx]["taper"])
    return structure(region.data(idx),base,region.items[idx]["center"])


@torch.no_grad()
def run():
    protocol()
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark=False
    torch.backends.cuda.matmul.allow_tf32=False
    r=TrainingRegion()
    r.initialize_observers()
    pure=torch.load(OUT/"runs/fidelity/300.pt",map_location=r.device,weights_only=True)
    task=torch.load(OUT/"runs/response/300.pt",map_location=r.device,weights_only=True)
    from verify import prior
    model=prior.Correction().to(r.device).eval()
    target=[pooled(t.forward(r.join_ref)) for t in r.observers]
    readings=[]
    for step in (0,25,100,300):
        state=torch.load(OUT/"runs/fidelity"/f"{step}.pt",map_location=r.device,weights_only=True)
        model.load_state_dict(state["model"])
        edited=r.joint(r.pair(model))
        for i,o in enumerate(r.observers):
            readings.append(dict(step=step,lesion=r.cards[i]["lesion"],raw_native_logit=float(pooled(o.forward(edited))),
                                 matched_reference_logit=float(target[i])))
    write_rows(OUT/"results"/"fidelity_正式窗口原始响应.csv",readings)
    model.load_state_dict(pure["model"])
    endpoint=r.pair(model)
    baseline=[written_image_structure(r,i,endpoint[i]) for i in range(2)]
    rows=[]
    choices=[]
    for mix in GRID:
        state={k:torch.lerp(v,task["model"][k],mix) for k,v in pure["model"].items()}
        model.load_state_dict(state)
        samples=r.pair(model)
        ct=r.joint(samples)
        deficits=[]
        ok=True
        for i in range(2):
            df=written_image_structure(r,i,samples[i])
            diffs={k:float(df[k]-baseline[i][k]) for k in MARGINS}
            feasible=all(v<=MARGINS[k]+.001 for k,v in diffs.items())
            resp=pooled(r.observers[i].forward(ct))
            deficit=float(F.relu(target[i]-resp))
            deficits.append(deficit)
            row=dict(mixture=mix,lesion=r.cards[i]["lesion"],feasible=int(feasible),response=float(resp),
                     reference_deficit=deficit,**{k+"_extra_hu":v for k,v in diffs.items()})
            rows.append(row)
            ok&=feasible
        if ok:
            choices.append((max(deficits),mix,state))
    assert choices
    max_deficit,mix,state=min(choices,key=lambda v:(v[0],v[1]))
    model.load_state_dict(state)
    opt=torch.optim.AdamW(model.parameters(),lr=.0005,weight_decay=.0001)
    output=save_weights("constrained",300,model,opt,0.0)
    r.endpoint("constrained","constrained_300",model,0.0,collect_logits=False)
    write_rows(OUT/"results"/"输出误差约束试验.csv",rows)
    save(OUT/"admin"/"output_constraints.json",dict(case=r.case,margins_hu=MARGINS,
        globally_selected_mix=mix,max_reference_deficit=max_deficit,selection_data="both L229 sites only",
        initial_models=["fidelity_300","response_300"],scope="five parameter interpolation points and measured image-space feasibility",
        weights_sha256=sha(output)))
    print(mix,max_deficit,flush=True)


if __name__=="__main__":
    run()

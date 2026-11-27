"""Repeat the fit on an actual routine-only detection in the original training split."""
from pathlib import Path
import numpy as np
import torch
import fit_probe as core
from fit_probe import ROOT,SEED,read,table,dump,save,prior


def main():
    torch.set_num_threads(5)
    torch.manual_seed(SEED+33)
    training=table(ROOT/"results/训练患者正式读出分层.csv")
    d={(x["case"],x["lesion"]):float(x["delta_whole"]) for x in table(ROOT/"results/按独立病灶汇总代理与整卷.csv")
       if x["against_founddiff"]=="routine"}
    available=[x for x in training if x["founddiff"]=="0" and x["routine"]=="1"]
    assert len(available)==3
    selected=max(available,key=lambda x:(d[(x["case"],x["lesion"])],x["lesion"]))
    bank,refs=core.load_stamped_bank()
    candidates=[p for p in bank["lesion_region"] if p["lesion_id"]==selected["lesion"]]
    ref=next(x for x in refs[selected["case"]] if x["lesion"]==selected["lesion"])
    target=np.asarray([float(ref["x"]),float(ref["y"]),int(ref["native_z"])])
    item=min(candidates,key=lambda p:(np.linalg.norm(np.asarray(p["xyz"])-target),p["item_id"]))
    plan=dict(case=selected["case"],lesion=selected["lesion"],diagnosis=selected["diagnosis"],
         patch=item["item_id"],selection="greatest whole-dose logit improvement among true routine-only matches in training",
         candidates=[x["lesion"] for x in available],test_patients_used=False)
    dump(core.OUT/"missed_plan.json",plan)
    net=prior.frozen_network(torch.device("cuda"))
    states=[core.as_tensor(item,torch.device("cuda"))]
    models={name:prior.Correction().cuda() for name in ("fidelity","task")}
    metrics=core.check_panel(models["fidelity"],net,[item],states,"founddiff",0)
    grads,updates=[],[]
    schedule=core.optimization(net,[item],states,models,metrics,grads,updates)
    for name,model in models.items():
        torch.save(model.state_dict(),core.OUT/f"missed_{name}.pt")
    save(ROOT/"results/实际漏检囊肿拟合检查点.csv",metrics)
    save(ROOT/"results/实际漏检囊肿梯度.csv",grads)
    save(ROOT/"results/实际漏检囊肿更新.csv",updates)
    outputs=core.publish({**models,"routine_core":None},[item],states)
    dump(core.OUT/"missed_complete.json",dict(schedules=schedule,images=outputs))
    print(plan,schedule,flush=True)


if __name__=="__main__":
    main()

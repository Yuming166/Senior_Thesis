"""Compare the previous small observer with the locked whole-volume score."""
from pathlib import Path
from collections import defaultdict
import argparse
import sys

import nibabel as nib
import numpy as np
from scipy.stats import spearmanr
import torch
import torch.nn.functional as F

ROOT=Path(__file__).resolve().parent
SFT=ROOT.parent/"atlasnet-founddiff-detection-sft-v1"
sys.path.insert(0,str(SFT))
import fit_probe as diag
import fit as prior
from study import BASE,TRAIN_CASES,LD,digest,read,dump,save,table,THRESHOLD
from score import imp,old,spatial,maximum
from atlas_audit_paths import native_map, native_ct

R=ROOT/"results"
ARMS=("raw","founddiff","routine")
DIAGNOSTIC_ARMS=("routine_core","fit_fidelity","fit_task")


def same_topk(net_volume,mask):
    return float(prior.soft_peak(net_volume,mask))


def native_local(vol,item):
    x,y,z=item["xyz"]
    size=item["fd"].shape[-1]//2
    sl=(slice(x-size,x+size),slice(y-size,y+size),slice(z-prior.Z_HALF,z+prior.Z_HALF+1))
    return np.ascontiguousarray(np.moveaxis(np.asarray(vol[sl],dtype=np.float32),2,0))


def probe_values(net,item,arm,p_map,ct_map,device):
    volume=native_local(ct_map,item)
    prob=native_local(p_map,item)
    event=torch.from_numpy(item["mask"]).unsqueeze(0).to(device)
    mapped=prior.atlas_mask(event)
    proxy=net(prior.atlas_input(torch.from_numpy(volume).unsqueeze(0).to(device)))[:,prior.REGION].float()
    inverse=np.log(np.clip(prob,1e-7,1-1e-7)/np.clip(1-prob,1e-7,1-1e-7))
    native_tensor=torch.from_numpy(inverse[None]).to(device)
    inverse_ras=native_tensor.transpose(-1,-2).flip((-2,-1)).unsqueeze(1)
    resampled=F.interpolate(inverse_ras,size=(32,64,64),mode="trilinear",align_corners=False)[:,0]
    return dict(arm=arm,patch=item["item_id"],case=item["case"],stratum=item["stratum"],lesion=item["lesion_id"],
                x=item["xyz"][0],y=item["xyz"][1],z=item["xyz"][2],
                proxy_logit=same_topk(proxy,mapped),whole_roi_logit=same_topk(resampled,mapped),
                whole_roi_max_probability=float(prob[item["mask"]].max()))


def frozen_points(case,arm,ct_path):
    det=BASE/"atlasnet-ld-blind-v1"
    ext=imp("locked_candidate_extract",det/"candidates/extract.py")
    assert digest(det/"candidates/extract.py")==read(det/"candidates/frozen.json")["files"]["extract.py"]
    model=read(ext.DATASET)["labels"]
    probability=Path(native_map(case,arm))
    detected=probability.with_name("segmentation.nii.gz")
    receipt=read(probability.with_name("complete.json"))
    assert receipt["source_sha256"]==digest(ct_path)
    assert all(digest(p)==receipt["outputs_sha256"][p.name] for p in (probability,detected))
    reference=read(det/"inference"/case/"complete.json")
    fields=("model_sha256","patch_size","configuration","mirror_axes","gaussian","tile_step_size","logit_dtype","cuda_autocast","versions")
    assert all(receipt[k]==reference[k] for k in fields)
    old.PID=case
    if arm in ("raw","routine"):
        a=old.checked_archive(arm)
    else:
        shape=nib.load(ct_path)
        maps=[nib.load(d) for d in (detected,probability)]
        assert all(m.shape==shape.shape and np.allclose(m.affine,shape.affine,atol=1e-4) for m in maps)
        a,_=ext.extract_arrays(case,*[np.asanyarray(m.dataobj).T for m in maps],shape.affine,
                              read(LD/(case+".json")),model,5)
    assert len(a)==5
    return [dict(r,case=case,alias=case,candidate=r["candidate_id"],z_mm=float(r["slice_z_mm"])) for r in a]


def match_and_write(cases,probe_cases):
    locks={}
    for case in cases:
        all_arms=ARMS+DIAGNOSTIC_ARMS if case in probe_cases else ARMS
        locks[case]={arm:frozen_points(case,arm,native_ct(case,arm)) for arm in all_arms}
    dump(ROOT/"admin/candidates_frozen.json",locks)
    refs=table(BASE/"blind-astra-v1/results/reference.csv")
    rows,points,by_case=[],[],[]
    for case,arms in locks.items():
        annotations=[dict(r,alias=case) for r in refs if r["case"]==case]
        g=read(LD/(case+".json"))
        for arm,selected in arms.items():
            hits=spatial.assignments([p for p in selected if float(p["score"])>=THRESHOLD],annotations,[case])
            alarms=sum(float(p["score"])>=THRESHOLD and p["candidate"] not in hits for p in selected)
            by_case.append(dict(case=case,arm=arm,detected="|".join(sorted(hits.values())),count=len(hits),
                                unmatched=alarms,known_lesions=len(annotations)))
            for p in selected:
                points.append(dict(case=case,arm=arm,rank=p["rank"],score=p["score"],candidate=p["candidate"],
                               x=p["x"],y=p["y"],z_mm=p["slice_z_mm"],matched=hits.get(p["candidate"],""),
                               called=int(float(p["score"])>=THRESHOLD)))
            for r in annotations:
                eligible=[p for p in selected if spatial.errors(p,r)["eligible"]]
                best=max(eligible,key=lambda a:float(a["score"])) if eligible else None
                out=native_map(case,arm)
                rows.append(dict(case=case,lesion=r["lesion"],diagnosis=r["diagnosis"],arm=arm,
                    lesion_hit=int(r["lesion"] in hits.values()),native_probability_max=maximum(out,g,r),
                    best_eligible_rank=best["rank"] if best else "",best_eligible_score=best["score"] if best else ""))
    save(R/"训练患者整卷逐灶.csv",rows)
    save(R/"训练患者整卷候选.csv",points)
    save(R/"训练患者整卷报警.csv",by_case)
    return rows


def summarize(observations):
    pairs=defaultdict(dict)
    for row in observations:
        if row["arm"] in ARMS:
            pairs[row["patch"]][row["arm"]]=row
    gaps=[]
    for key,pool in pairs.items():
        assert set(pool)==set(ARMS)
        for against in ("raw","routine"):
            baseline=pool["founddiff"]
            scan=pool[against]
            gaps.append(dict(patch=key,case=baseline["case"],lesion=baseline["lesion"],
                 stratum=baseline["stratum"],against_founddiff=against,
                 delta_proxy=scan["proxy_logit"]-baseline["proxy_logit"],
                 delta_whole=scan["whole_roi_logit"]-baseline["whole_roi_logit"],
                 delta_native_max=scan["whole_roi_max_probability"]-baseline["whole_roi_max_probability"]))
    save(R/"训练代理与整卷变化.csv",gaps)
    lesion_bins=defaultdict(list)
    for row in gaps:
        if row["lesion"]:
            lesion_bins[(row["case"],row["lesion"],row["against_founddiff"])].append(row)
    aggregate=[]
    for (case,lesion,observation),rows in sorted(lesion_bins.items()):
        med={k:float(np.median([r[k] for r in rows])) for k in ("delta_proxy","delta_whole","delta_native_max")}
        aggregate.append(dict(case=case,lesion=lesion,against_founddiff=observation,number_of_patches=len(rows),**med))
    save(R/"按独立病灶汇总代理与整卷.csv",aggregate)
    stats=[]
    named={"lesion_blocks":[r for r in gaps if r["lesion"]],
           "lesion_sites":aggregate,
           "normal_blocks":[r for r in gaps if r["stratum"]=="normal_liver"],
           "vascular_blocks":[r for r in gaps if r["stratum"]=="vessel"]}
    for group,data in named.items():
        for comparison in ("raw","routine"):
            v=[r for r in data if r["against_founddiff"]==comparison]
            a=np.array([r["delta_proxy"] for r in v])
            b=np.array([r["delta_whole"] for r in v])
            already=b>0.25
            stats.append(dict(group=group,comparison=comparison,n=len(v),
                 full_up=int(already.sum()),both_up=int((already&(a>0.25)).sum()),
                 whole_up_observer_down=int((already&(a< -0.25)).sum()),
                 whole_up_observer_small=int((already&(np.abs(a)<=0.25)).sum()),
                 signed_direction_agreement=float(np.mean(np.sign(a)==np.sign(b))),
                 spearman=float(spearmanr(a,b).statistic)))
    save(R/"训练反馈方向汇总.csv",stats)
    return stats,aggregate


@torch.inference_mode()
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--baseline-only",action="store_true")
    args=parser.parse_args()
    torch.set_num_threads(5)
    panel_plan=read(ROOT/"fit/plan.json")
    selected={p["item_id"] for p in panel_plan["patches"]}
    chosen_cases=set(panel_plan["cases"])
    missed=ROOT/"fit/missed_plan.json"
    if missed.exists() and not args.baseline_only:
        miss=read(missed)
        chosen_cases.add(miss["case"])
        selected.add(miss["patch"])
        import time
        while not all(Path(native_map(miss["case"],arm)).is_file() for arm in DIAGNOSTIC_ARMS):
            time.sleep(4)
    bank,_=diag.load_stamped_bank()
    device=torch.device("cuda")
    net=prior.frozen_network(device)
    baseline_cache=ROOT/"admin/whole_baseline_responses.csv"
    cached=baseline_cache.exists() and not args.baseline_only
    observations=[] if not cached else table(baseline_cache)
    if cached:
        for row in observations:
            for k in ("proxy_logit","whole_roi_logit","whole_roi_max_probability"):
                row[k]=float(row[k])
        assert len(observations)==sum(len(group) for group in bank.values())*len(ARMS)
    for case in TRAIN_CASES:
        prepared=ARMS if not cached else ()
        if not args.baseline_only and case in chosen_cases:
            prepared+=DIAGNOSTIC_ARMS
        if not prepared:
            continue
        maps={arm:np.asanyarray(nib.load(native_map(case,arm)).dataobj) for arm in prepared}
        images={arm:np.asanyarray(nib.load(native_ct(case,arm)).dataobj) for arm in prepared}
        for group in bank.values():
            for q in group:
                if q["case"]!=case:
                    continue
                for arm in prepared:
                    if arm in DIAGNOSTIC_ARMS and q["item_id"] not in selected:
                        continue
                    observations.append(probe_values(net,q,arm,maps[arm],images[arm],device))
        print(case,"patch responses audited",flush=True)
    if args.baseline_only:
        save(baseline_cache,observations)
        stats,_=summarize(observations)
        for row in stats:
            print(row,flush=True)
        return
    save(R/"训练代理与整卷连续响应.csv",observations)
    match_and_write(TRAIN_CASES,chosen_cases)
    stats,_=summarize(observations)
    for row in stats:
        print(row,flush=True)
    dump(ROOT/"admin/complete.json",{"threshold":THRESHOLD,"cases":list(TRAIN_CASES),
         "frozen_candidate_sha256":digest(ROOT/"admin/candidates_frozen.json"),
         "files":{p.name:digest(p) for p in R.iterdir() if p.is_file()}})


if __name__=="__main__":
    main()

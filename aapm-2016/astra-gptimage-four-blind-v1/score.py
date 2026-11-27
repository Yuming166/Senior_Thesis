"""Freeze candidate files and calculate per-variant, paired-draw, and offline oracle summaries."""
from datetime import datetime, timezone
from importlib.util import spec_from_file_location, module_from_spec
from pathlib import Path
import math
import sys

import numpy as np
from scipy.optimize import linear_sum_assignment

ROOT=Path(__file__).resolve().parent
BASE=ROOT.parent
PREVIOUS=BASE/"atlasnet-slab-reference-five-v1"
RES=ROOT/"results"
RUNS=ROOT/"runs"
ARMS=("direct1","direct2","guided1","guided2")


def module(name,path):
    spec=spec_from_file_location(name,path)
    mod=module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


legacy=module("original_locked_assess",BASE/"astra-gptimage-paired-pilot-v1/detection/assess.py")
sys.path.insert(0,str(PREVIOUS))
matched=module("frozen_five_variant_match",PREVIOUS/"score.py")
sys.path.pop(0)
scorer=module("frozen_matching",BASE/"atlasnet-ld-blind-v1/evaluation/score_atlas.py")
assert legacy.T==matched.THRESHOLD==0.5754687786102295


def freeze(plan):
    frozen_inputs=legacy.read(ROOT/"admin/generation_inputs_frozen.json")
    assert all(legacy.sha(ROOT/path)==h for path,h in frozen_inputs.items())
    prior_attempts={}
    source_hashes={}
    all_ready=legacy.read(ROOT/"admin/all_outputs_ready.json")
    assert all_ready["slots"]==all_ready["completed"]==len(plan)*len(ARMS)
    for packet in plan:
        alias=packet["id"]
        run=RUNS/alias
        legacy.STUDY=run
        legacy.HERE=run/"detection"
        legacy.PID=legacy.read(run/"inputs/source.json")["case"]
        entries={}
        for a in ARMS:
            out=run/"outputs"
            failed=out/(a+".unavailable.json")
            if failed.exists():
                assert not (out/(a+".png")).is_file()
                entries[a]={"status":"generation_failed"}
                continue
            png=out/(a+".png")
            record=legacy.read(out/(a+".json"))
            assert record["alias"]==alias and record["output"]==str(png)
            qc=legacy.read(run/"reconstruction"/a/"qc.json")
            image_sha=legacy.sha(png)
            if qc.get("edit_sha256"):
                assert image_sha==qc["edit_sha256"]
            row=dict(status="qc_pass" if qc["arm_pass"] else "qc_failed",image_sha256=image_sha,
                     prompt_sha256=legacy.sha(run/"prompts"/("direct.txt" if a.startswith("direct") else "guided.txt")))
            entries[a]=row
            if qc["arm_pass"]:
                data=legacy.freeze_edited(a)
                assert len(data)==5
                row["candidates_sha256"]=legacy.sha(legacy.HERE/a/"primary.csv")
                row["native_models_sha256"]=legacy.sha(legacy.HERE/a/"frozen.json")
            else:
                row["failed_gates"]=sorted({name for p in qc.get("panels",[]) for name,ok in p["checks"].items() if not ok})
                if not qc.get("canvas_pass",True):
                    row["failed_gates"].append("canvas")
                if qc.get("geometry_error"):
                    row["failed_gates"].append(qc["geometry_error"])
        prior_attempts[alias]=entries
        source_hashes[alias]=legacy.sha(run/"inputs/source.png")
    path=ROOT/"admin/candidates_frozen.json"
    data=dict(attempts=prior_attempts,source_sha256=source_hashes,threshold=legacy.T,
              generator_input_lock_sha256=legacy.sha(ROOT/"admin/generation_inputs_frozen.json"))
    if path.is_file():
        prior=legacy.read(path)
        assert all(prior[k]==v for k,v in data.items())
    else:
        legacy.dump(path,dict(utc=datetime.now(timezone.utc).isoformat(),**data))
    return prior_attempts


def labeled_reader_status(run, ref):
    obs=legacy.read(run/"prompts/guidance.json")
    source=legacy.read(run/"inputs/source.json")
    raw=legacy.read(ROOT/"raw"/(run.name+".json"))
    geom=legacy.read(Path(source["source_nifti"]).with_suffix(".json"))

    def candidate_matches(n):
        plane=source["panels"][n["z"]-1]["z_index"]
        return bool(scorer.errors(dict(x=n["x"],y=n["y"],z_mm=geom["z_mm"][plane]),ref)["eligible"])
    return (obs["nominations"], obs["used"]["confidence"] if obs["used"] else "",
            int(bool(obs["used"]) and candidate_matches(obs["used"])),
            int(any(candidate_matches(n) for n in raw["candidates"])))


def evaluate_arm(a,rows,refs,target):
    hits,fp,_,lesions,candidates=matched.match_arm(a,rows,refs,target,scorer)
    missed=[r for r in candidates if r["called"] and not r["matched"]]
    assert len(missed)==fp
    return dict(hits=set(hits),fp=fp,lesions=lesions,candidates=candidates,unmatched=missed)


def alarm_changes(raw,cur,ref):
    """Spatially compare unmatched centers using the previous blind-reader 3D duplicate gate."""
    if not raw or not cur:
        return len(cur),len(raw)
    cost=np.full((len(raw),len(cur)),1e4)
    for i,a in enumerate(raw):
        for j,b in enumerate(cur):
            dz=abs(float(a["z_mm"])-float(b["z_mm"]))
            d=math.sqrt(((float(a["x"])-float(b["x"]))*float(ref["sx"]))**2+
                        ((float(a["y"])-float(b["y"]))*float(ref["sy"]))**2+dz**2)
            if dz<=8 and d<=10:
                cost[i,j]=d
    x,y=linear_sum_assignment(cost)
    same=int((cost[x,y]<1e4).sum())
    return len(cur)-same,len(raw)-same


def plusjoin(seq):
    return "|".join(sorted(seq))


def score_one(alias,anchor,attempts,refs):
    run=RUNS/alias
    pid=anchor["case"]
    target=anchor["target"]
    case_refs=[dict(r,alias=pid) for r in refs if r["case"]==pid]
    ref=next(r for r in case_refs if r["lesion"]==target)
    legacy.PID=pid
    base_raw=evaluate_arm("raw",legacy.checked_archive("raw"),case_refs,target)
    base_routine=evaluate_arm("routine",legacy.checked_archive("routine"),case_refs,target)
    prior=anchor["slab_control"]
    assert int(prior["raw_tp"])==len(base_raw["hits"]) and int(prior["routine_tp"])==len(base_routine["hits"])
    assert int(prior["raw_fp"])==base_raw["fp"] and int(prior["routine_fp"])==base_routine["fp"]
    assert target not in base_raw["hits"] and target in base_routine["hits"]
    actual,per_lesion,per_candidate=[],[],[]
    for v in (base_raw,base_routine):
        per_lesion.extend(v["lesions"])
        per_candidate.extend(v["candidates"])
    nominations,conf,selected_hit,any_hit=labeled_reader_status(run,ref)
    readout=dict(alias=alias,target=target,case=pid,nominated=nominations,nomination_confidence=conf,
                 guided_used_target=selected_hit,reader_any_target=any_hit,guided_fallback=int(not nominations))
    for a,entry in attempts.items():
        raw_fp=base_raw["fp"]
        used=a if entry["status"]=="qc_pass" else "raw"
        if used=="raw":
            eval_arm=base_raw
            local=None
        else:
            p=run/"detection"/a/"primary.csv"
            assert legacy.sha(p)==entry["candidates_sha256"]
            eval_arm=evaluate_arm(a,legacy.readcsv(p),case_refs,target)
            per_lesion.extend(eval_arm["lesions"])
            per_candidate.extend(eval_arm["candidates"])
            local=matched.local_maximum(run/"detection"/a/"native"/pid/"liver_lesion_probability.nii.gz",ref,scorer)
        hit=int(target in eval_arm["hits"])
        lost, gained=base_raw["hits"]-eval_arm["hits"],eval_arm["hits"]-base_raw["hits"]
        fp=eval_arm["fp"]
        new_fp,ceased_fp=alarm_changes(base_raw["unmatched"],eval_arm["unmatched"],ref)
        t=next(v for v in eval_arm["lesions"] if v["is_target"])
        actual.append(dict(alias=alias,case=pid,target=target,arm="direct" if a.startswith("direct") else "guided",
                    draw=int(a[-1]),variant=a,status=entry["status"],effective_version=used,
                    fallback_guidance=int(a.startswith("guided") and not nominations),
                    target_hit=hit,raw_hit_ids=plusjoin(base_raw["hits"]),effective_hit_ids=plusjoin(eval_arm["hits"]),
                    retained_ids=plusjoin(base_raw["hits"]&eval_arm["hits"]),lost_ids=plusjoin(lost),lost_count=len(lost),
                    newly_detected_ids=plusjoin(gained),total_hit=len(eval_arm["hits"]),
                    raw_fp=raw_fp,fp=fp,extra_net_fp=fp-raw_fp,new_fp_locations=new_fp,ceased_fp_locations=ceased_fp,
                    target_top5_score=t["eligible_top5_score"] if used!="raw" else "",
                    target_3d_error_mm=t["matched_3d_error_mm"] if used!="raw" else "",
                    target_local_max=local,
                    failed_gates=plusjoin(entry.get("failed_gates",[]))))
    for row in per_lesion+per_candidate:
        row["alias"]=alias
    return actual,per_lesion,per_candidate,readout


def offline_oracle(rows,plan):
    results=[]
    for alias in plan:
        subset=[r for r in rows if r["alias"]==alias]
        for branch in ("direct","guided","pooled"):
            valid=[r for r in subset if r["status"]=="qc_pass" and (branch=="pooled" or r["arm"]==branch)]
            hits=[r for r in valid if r["target_hit"]]
            safe=[r for r in hits if not r["lost_count"] and r["extra_net_fp"]<=0]
            chosen=max(valid,key=lambda r:(r["target_hit"],-r["lost_count"],-max(r["extra_net_fp"],0),
                         r["total_hit"],-r["fp"],r["arm"]=="direct",-r["draw"]),default=None)
            print_label=lambda r:r["variant"] if r else ""
            results.append(dict(alias=alias,target=subset[0]["target"],arm=branch,valid_candidates=len(valid),
                            target_recoverable=int(bool(hits)),number_recovered=len(hits),
                            target_recoverable_at_no_extra_fp_and_keep_raw=int(bool(safe)),
                            oracle_best=print_label(chosen),
                            oracle_hit=chosen["target_hit"] if chosen else "",
                            oracle_lost_ids=chosen["lost_ids"] if chosen else "",
                            oracle_fp=chosen["fp"] if chosen else "",
                            oracle_fp_delta=chosen["extra_net_fp"] if chosen else ""))
    return results


def main():
    plan=legacy.read(ROOT/"admin/plan.json")
    attempts=freeze(plan)
    anchors=legacy.read(ROOT/"admin/anchors.json")
    refs=legacy.readcsv(BASE/"blind-astra-v1/results/reference.csv")
    results,lesions,candidates,readouts=[],[],[],[]
    for alias in sorted(anchors):
        trial,per_lesion,per_candidate,readout=score_one(alias,anchors[alias],attempts[alias],refs)
        results.extend(trial)
        lesions.extend(per_lesion)
        candidates.extend(per_candidate)
        readouts.append(readout)
    oracle=offline_oracle(results,sorted(anchors))
    groups=[]
    for branch in ("direct","guided"):
        for draw in (1,2):
            sel=[r for r in results if r["arm"]==branch and r["draw"]==draw]
            groups.append(dict(arm=branch,draw=draw,n=len(sel),qc_pass=sum(r["status"]=="qc_pass" for r in sel),
                           hits=sum(r["target_hit"] for r in sel),lost=sum(r["lost_count"] for r in sel),
                           fp_raw=sum(r["raw_fp"] for r in sel),fp=sum(r["fp"] for r in sel),
                           fp_new_locations=sum(r["new_fp_locations"] for r in sel)))
    outputs={"逐次生成和检测.csv":results,"整卷逐灶.csv":lesions,"全部固定候选.csv":candidates,
             "Astra盲态提名核对.csv":readouts,"离线最优选图.csv":oracle,"组别与重复汇总.csv":groups}
    for name,rows in outputs.items():
        legacy.save(RES/name,rows)
    legacy.dump(RES/"complete.json",dict(candidates_frozen_sha256=legacy.sha(ROOT/"admin/candidates_frozen.json"),
                 threshold=legacy.T, groups=groups, oracle=oracle, hashes={n:legacy.sha(RES/n) for n in outputs}))
    print(groups,flush=True)
    print([(o["target"],o["arm"],o["number_recovered"],o["target_recoverable_at_no_extra_fp_and_keep_raw"]) for o in oracle],flush=True)


if __name__=="__main__":
    main()

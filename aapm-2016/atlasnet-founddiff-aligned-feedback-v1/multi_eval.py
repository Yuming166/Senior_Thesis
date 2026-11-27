"""Report attainable matched-alarm operating points and patient-wise lesion changes."""
import argparse

import nibabel as nib
import numpy as np
from scipy.optimize import linear_sum_assignment

from multi_common import ARMS, EXP, OLD, protocol
from shared_common import THRESHOLD, cohorts, read, write_rows
from shared_score import describe, freeze, refs, source, spatial


def frontier(pack):
    geometry={}
    for case,(points,labels) in pack.items():
        coords=np.full((len(points),len(labels)),1.e6)
        for i,c in enumerate(points):
            for j,r in enumerate(labels):
                err=spatial.errors(c,r)
                if err["eligible"]:
                    coords[i,j]=err["normalized_cost"]
        geometry[case]=(np.array([p["score"] for p in points],dtype=np.float64), coords,
                        np.array([r["diagnosis"]=="Cancer (metastasis)" for r in labels],dtype=bool))
    all_scores={float(r) for score,_,_ in geometry.values() for r in score}
    assert all_scores
    ordered=sorted({float(np.nextafter(max(all_scores),np.inf)),THRESHOLD,*all_scores},reverse=True)
    total=sum(int(x.sum()) for _,_,x in geometry.values())
    assert total==10
    for cut in ordered:
        true=alarms=0
        for score, costs, meta in geometry.values():
            eligible=score>=cut
            q=costs[eligible]
            a,b=linear_sum_assignment(q)
            valid=q[a,b]<1.e6
            true+=int(meta[b[valid]].sum())
            alarms+=int(eligible.sum()-valid.sum())
        yield dict(threshold=cut,misses=total-true,metastases=true,denominator=total,
                   unmatched=alarms,unmatched_per_case=alarms/len(pack))


def point(pack, threshold):
    result={}
    for case,(points,labels) in pack.items():
        filtered=[p for p in points if p["score"]>=threshold]
        hits=set(spatial.assignments(filtered,labels,[case]).values())
        true={r["lesion"] for r in labels if r["diagnosis"]=="Cancer (metastasis)"}
        result[case]=(hits & true,len(filtered)-len(hits),hits)
    return result


def get_packs(mode, names):
    cases=list(cohorts()["validation"])
    groups={}
    examinations=[]
    for name in names:
        candidate={}
        for case in cases:
            if mode=="atlas":
                p=freeze(case,name,"validation")
            else:
                saved=EXP/"clip"/name/(case+".json")
                p=read(saved)["candidates"] if saved.exists() else None
            if p is not None:
                path,_=source(case,name,"validation")
                candidate[case]=(p,refs(case,nib.load(path))[0])
        if len(candidate)!=len(cases):
            print(mode,name,len(candidate),"/",len(cases),flush=True)
            continue
        if mode=="atlas":
            for case,(p,_) in candidate.items():
                whole,annotations,_=describe(case,name,"validation",p)
                examinations.extend(dict(**q,patient_top5_unmatched=whole["top5_unmatched"],
                                          patient_top50_unmatched=whole["top50_unmatched"]) for q in annotations)
        groups[name]=candidate
    return groups,examinations


def run(mode,names,old_only):
    protocol()
    groups,events=get_packs(mode,names)
    folder=EXP/"results"
    if not groups:
        return
    if mode=="atlas" and not old_only:
        write_rows(folder/"AtlasNet固定阈值逐灶.csv",events)
    op=[]
    patients=[]
    details=[]
    tradeoffs={}
    keys={}
    weight_budgets=(.5,1.,4.375) if mode=="clip" else (.5,1.)
    for arm,pack in groups.items():
        track=list(frontier(pack))
        write_rows(folder/f"{mode}_FROC_{arm}.csv",track)
        if mode=="clip":
            default=min(row["threshold"] for row in track)
            work=[("default_components", default)]
        else:
            work=[("fixed_wide", THRESHOLD)]
            legacy=point({c:(p[:5],r) for c,(p,r) in pack.items()},THRESHOLD)
            tradeoffs[arm,"fixed_top5"]=legacy
            keys[arm,"fixed_top5"]=THRESHOLD
        for budget in weight_budgets:
            q=max((q for q in track if q["unmatched"]<=round(budget*len(pack))),
                  key=lambda q:(q["metastases"],-q["unmatched"],q["threshold"]))
            work.append((str(budget),q["threshold"]))
        for label,threshold in work:
            tradeoffs[arm,label]=point(pack,threshold)
            keys[arm,label]=threshold
    compare=[("founddiff",a) for a in groups if a!="founddiff"]
    compare.extend([("multi_A","multi_B"),("multi_A","multi_C"),("multi_B","multi_D"),("multi_C","multi_D"),
                    ("multi_A_time","multi_B"),("multi_A_time","multi_C"),("multi_A_time","multi_D")])
    for (arm,label),out in tradeoffs.items():
        threshold=keys[arm,label]
        op.append(dict(arm=arm,operating_point=label,threshold=threshold,cases=len(out),
            metastases=sum(len(ids) for ids,_,_ in out.values()),total=10,unmatched_total=sum(x[1] for x in out.values()),
            unmatched_per_case=np.mean([x[1] for x in out.values()]),
            hit_ids="|".join(sorted(k for ids,_,_ in out.values() for k in ids))))
        for case,(ids,alarms,all_hits) in out.items():
            patients.append(dict(arm=arm,operating_point=label,threshold=threshold,
                 case=case,metastases="|".join(sorted(ids)),all_verified_hits="|".join(sorted(all_hits)),unmatched=alarms))
        for base,variant in compare:
            if variant!=arm or (base,label) not in tradeoffs:
                continue
            for case,(now,alarms,_) in out.items():
                before,n,_=tradeoffs[base,label][case]
                details.append(dict(base=base,arm=arm,operating_point=label,case=case,
                    acquired="|".join(sorted(now-before)),retained="|".join(sorted(now&before)),
                    lost="|".join(sorted(before-now)),unmatched_before=n,unmatched_after=alarms))
    suffix="_previous" if old_only else ""
    write_rows(folder/f"{mode}{suffix}_报警工作点.csv",op)
    write_rows(folder/f"{mode}{suffix}_每例报警与命中.csv",patients)
    write_rows(folder/f"{mode}{suffix}_逐灶得失.csv",details)
    print(mode,list(groups),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("observer",choices=("atlas","clip"))
    p.add_argument("--previous",action="store_true")
    a=p.parse_args()
    names=("founddiff","response_300") if a.observer=="clip" else OLD
    run(a.observer,names if a.previous else (*names,*ARMS),a.previous)

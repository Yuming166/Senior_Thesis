"""Apply the original five-candidate AtlasNet scoring to each native CT."""
import argparse
import csv
import json
import sys

import nibabel as nib
import numpy as np

from cap_prepare import CAP, TARGETS, background, sha, write_json
from official_roi import BASE, ORIGINAL

sys.path.insert(0,str(ORIGINAL))
from observer_audit import spatial, imp, maximum
from study import LD, THRESHOLD

ARMS=("founddiff","reference","fidelity","aligned","limited")
DETECTOR=BASE/"atlasnet-ld-blind-v1"
REFERENCES=BASE/"blind-astra-v1/results/reference.csv"


def read(path):
    return json.loads(path.read_text())


def write(path,rows):
    with path.open("w",encoding="utf-8-sig",newline="") as target:
        writer=csv.DictWriter(target,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def native(case,arm):
    if arm=="founddiff":
        return ORIGINAL/"runs/founddiff"/case,background(case)
    if case=="L143" and arm=="reference":
        return ORIGINAL/"runs/routine_core"/case,ORIGINAL/"inputs/routine_core"/(case+".nii")
    return CAP/"runs"/arm/case,CAP/"inputs"/arm/(case+".nii")


def frozen(case,arm,geo,extractor):
    folder,ct=native(case,arm)
    receipt=read(folder/"complete.json")
    assert receipt["source_sha256"]==sha(ct)
    locked=read(DETECTOR/"inference"/case/"complete.json")
    fields=("model_sha256","patch_size","configuration","mirror_axes","gaussian","tile_step_size","logit_dtype","cuda_autocast","versions")
    assert all(receipt[k]==locked[k] for k in fields)
    sp=folder/"segmentation.nii.gz"
    pp=folder/"liver_lesion_probability.nii.gz"
    assert all(receipt["outputs_sha256"][p.name]==sha(p) for p in (sp,pp))
    ct=nib.load(ct)
    maps=[nib.load(p) for p in (sp,pp)]
    assert all(v.shape==ct.shape and np.allclose(v.affine,ct.affine,atol=1e-4) for v in maps)
    candidates,_=extractor.extract_arrays(case,*[np.asanyarray(v.dataobj).T for v in maps],
                    ct.affine,geo,read(extractor.DATASET)["labels"],5)
    assert len(candidates)==5
    return [dict(p,case=case,alias=case,candidate=p["candidate_id"],z_mm=float(p["slice_z_mm"])) for p in candidates],pp


def score_case(case,gate=False):
    extractor=imp("cap_frozen_candidate",DETECTOR/"candidates/extract.py")
    assert sha(DETECTOR/"candidates/extract.py")==read(DETECTOR/"candidates/frozen.json")["files"]["extract.py"]
    geo=read(LD/(case+".json"))
    with open(REFERENCES,encoding="utf-8-sig") as f:
        refs=[dict(x,alias=case) for x in csv.DictReader(f) if x["case"]==case]
    rows=[]
    alerts=[]
    protected={}
    arms=ARMS[:2] if gate else ARMS
    # All candidates are resolved and stored before comparing to any lesion coordinates.
    by_arm={arm:frozen(case,arm,geo,extractor) for arm in arms}
    write_json(CAP/"admin"/(case+("_资格候选.json" if gate else "_完整候选.json")),
               {arm:value[0] for arm,value in by_arm.items()})
    for arm,(candidates,prob) in by_arm.items():
        called=[p for p in candidates if float(p["score"])>=THRESHOLD]
        matched=spatial.assignments(called,refs,[case])
        protected[arm]=set(matched.values())
        for p in candidates:
            alerts.append(dict(case=case,arm=arm,candidate=p["candidate"],rank=p["rank"],score=p["score"],
                x=p["x"],y=p["y"],z_mm=p["z_mm"],called=int(p in called),matched=matched.get(p["candidate"],"")))
        for r in refs:
            eligible=[p for p in candidates if spatial.errors(p,r)["eligible"]]
            candidate=max(eligible,key=lambda p:float(p["score"])) if eligible else None
            rows.append(dict(case=case,arm=arm,lesion=r["lesion"],diagnosis=r["diagnosis"],
                        hit=int(r["lesion"] in protected[arm]),best_eligible_rank=candidate["rank"] if candidate else "",
                        finest_local_max=maximum(prob,geo,r)))
    if gate:
        ok=TARGETS[case] not in protected["founddiff"] and TARGETS[case] in protected["reference"]
        write_json(CAP/"admin"/(case+"_入组.json"),dict(case=case,lesion=TARGETS[case],baseline=sorted(protected["founddiff"]),
                    local_reference=sorted(protected["reference"]),eligible=ok,threshold=THRESHOLD))
        print(case,"eligible",ok,"targets",protected,flush=True)
    else:
        write(CAP/"results"/(case+"_整卷逐灶.csv"),rows)
        write(CAP/"results"/(case+"_整卷候选.csv"),alerts)
        summary=[dict(case=case,arm=arm,target=TARGETS[case],hit=int(TARGETS[case] in h),
                  count=len(h),new_recovered="|".join(sorted(h-protected["founddiff"])),
                  lost="|".join(sorted(protected["founddiff"]-h)),
                  unmatched=sum(q["called"] and not q["matched"] for q in alerts if q["arm"]==arm))
                 for arm,h in protected.items()]
        write(CAP/"results"/(case+"_整卷比较.csv"),summary)
        print(summary,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("case",choices=TARGETS)
    p.add_argument("--gate",action="store_true")
    args=p.parse_args()
    score_case(args.case,args.gate)

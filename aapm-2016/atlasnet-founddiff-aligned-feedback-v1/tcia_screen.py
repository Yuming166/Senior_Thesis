"""Freeze and score AtlasNet candidates against verified TCIA screenshot centers."""
import argparse
import csv
import json
from pathlib import Path

import nibabel as nib
import numpy as np

from cap_score import DETECTOR, imp, maximum, spatial, THRESHOLD, sha, read
from tcia_index import STUDY, csv_file
from tcia_localize import fetch_frames


def table(path):
    with path.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def labeled(case,volume):
    source=STUDY/"results"/(case+"_截图定位核验.csv")
    rows=table(source)
    assert all(r["split"]=="train" for r in rows)
    sx,sy=map(float,volume.header.get_zooms()[:2])
    return [dict(r,alias=case,x=float(r["native_x"]),y=float(r["native_y"]),
                 z_mm=float(r["z_mm"]),radius=float(r["workbook_radius"]),sx=sx,sy=sy)
            for r in rows if r["matched"]=="True"],rows


def points(case,arm,slices,expected):
    path=STUDY/"data"/"pilot"/case/(arm+".nii")
    folders=STUDY/"runs"/arm/case
    receipt=read(folders/"complete.json")
    assert sha(path)==receipt["source_sha256"]
    for k in ("model_sha256","patch_size","configuration","mirror_axes","gaussian","tile_step_size","logit_dtype","cuda_autocast","versions"):
        assert receipt[k]==expected[k]
    files=[folders/n for n in ("segmentation.nii.gz","liver_lesion_probability.nii.gz")]
    assert all(sha(f)==receipt["outputs_sha256"][f.name] for f in files)
    ct=nib.load(path)
    maps=[nib.load(f) for f in files]
    assert all(m.shape==ct.shape and np.allclose(m.affine,ct.affine,atol=1e-4) for m in maps)
    runs=DETECTOR/"candidates/extract.py"
    assert sha(runs)==read(runs.with_name("frozen.json"))["files"]["extract.py"]
    extractor=imp("tcia_frozen_candidate",runs)
    values,_=extractor.extract_arrays(case,*[np.asanyarray(m.dataobj).T for m in maps],
                                       ct.affine,slices,read(extractor.DATASET)["labels"],5)
    assert len(values)==5
    out=[dict(row,case=case,alias=case,candidate=row["candidate_id"],z_mm=float(row["slice_z_mm"])) for row in values]
    return out,files[-1]


def screen(case):
    photo=STUDY/"data"/"pilot"/case
    proof=read(photo/"pair_verified.json")
    frames=fetch_frames(photo,proof["series_uids"]["routine"]["uid"])
    geo=dict(case=case,z_mm=[r[0] for r in frames],instance=[r[1] for r in frames])
    refs,raw=labeled(case,nib.load(photo/"routine.nii"))
    assert refs
    expected=read(DETECTOR/"inference/L143/complete.json")
    arms=("founddiff","routine")
    pool={arm:points(case,arm,geo,expected) for arm in arms}
    (STUDY/"admin"/(case+"_候选冻结.json")).write_text(json.dumps({k:v[0] for k,v in pool.items()},indent=2)+"\n")
    outcomes={}
    event=[]
    alarms=[]
    for arm,(candidates,probability) in pool.items():
        called=[p for p in candidates if float(p["score"])>=THRESHOLD]
        matched=spatial.assignments(called,refs,[case])
        by_target=set(matched.values())
        outcomes[arm]=by_target
        for lesion in refs:
            best=max((p for p in candidates if spatial.errors(p,lesion)["eligible"]),
                     key=lambda p:float(p["score"]),default=None)
            event.append(dict(case=case,arm=arm,lesion=lesion["lesion"],diagnosis=lesion["diagnosis"],
                              hit=int(lesion["lesion"] in by_target),max_native_probability=maximum(probability,geo,lesion),
                              eligible_rank=best["rank"] if best else "",candidate_score=best["score"] if best else "",
                              x=lesion["x"],y=lesion["y"],z_mm=lesion["z_mm"]))
        alarms.append(dict(case=case,arm=arm,above_threshold=len(called),matched=len(matched),
                           unmatched=len(called)-len(matched),not_geometry_verified=len(raw)-len(refs)))
    csv_file(STUDY/"results"/(case+"_转移灶剂量筛查.csv"),event)
    csv_file(STUDY/"results"/(case+"_剂量筛查报警.csv"),alarms)
    contenders=[r["lesion"] for r in sorted(refs,key=lambda r:(r["radius"],r["lesion"]))
                if r["diagnosis"]=="Cancer (metastasis)" and r["lesion"] in outcomes["routine"]-outcomes["founddiff"]]
    report=dict(case=case,known_findings=len(raw),geometry_verified=len(refs),
                verified_metastases=sum(r["diagnosis"]=="Cancer (metastasis)" for r in refs),
                matched_f={r for r in outcomes["founddiff"]},matched_rd={r for r in outcomes["routine"]},
                complete_routine_only_metastases=contenders,
                first_for_scope_test=contenders[0] if contenders else None)
    report["matched_f"]=sorted(report["matched_f"])
    report["matched_rd"]=sorted(report["matched_rd"])
    (STUDY/"results"/(case+"_机制筛查.json")).write_text(json.dumps(report,indent=2,ensure_ascii=False)+"\n")
    print(report,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("cases",nargs="+")
    for case in p.parse_args().cases:
        screen(case)

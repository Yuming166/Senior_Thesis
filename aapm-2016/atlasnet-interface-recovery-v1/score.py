"""Freeze every candidate set, then use the same target and alarm operating point."""
from importlib.util import spec_from_file_location, module_from_spec
from pathlib import Path
from datetime import datetime, timezone
from collections import defaultdict
import argparse
import math

import nibabel as nib
import numpy as np
from scipy.optimize import linear_sum_assignment

from common import (BASE,GPT,LEGACY,SLABS,RUNS,ROOT,RES,ARMS,THRESHOLD,
                    digest,read,save,dump,table)


def imp(tag,path):
    spec=spec_from_file_location(tag,path)
    obj=module_from_spec(spec)
    spec.loader.exec_module(obj)
    return obj


old=imp("original_frozen_candidate_extraction",LEGACY/"detection/assess.py")
module_path=BASE/"atlasnet-ld-blind-v1/evaluation/score_atlas.py"
spatial=imp("original_fixed_spatial_scoring",module_path)
assert old.T==THRESHOLD


def maximum(path,ct_geo,ref):
    vol=nib.load(path)
    sx,sy,radius=(float(ref[k]) for k in ("x","y","radius"))
    _,limit=spatial.thresholds(ref)
    ok=np.flatnonzero(np.abs(np.asarray(ct_geo["z_mm"])-float(ref["z_mm"]))<=limit)
    assert len(ok) and ok[-1]-ok[0]+1==len(ok)
    x,y=np.ogrid[:512,:512]
    disk=(x-sx)**2+(y-sy)**2<=radius**2
    return float(np.asarray(vol.dataobj[:,:,ok[0]:ok[-1]+1])[disk].max())


def eval_arm(rows,refs,target):
    pid=refs[0]["case"]
    points=[dict(r,alias=pid,case=pid,candidate=r["candidate_id"],z_mm=float(r["slice_z_mm"])) for r in rows]
    above=[p for p in points if float(p["score"])>=THRESHOLD]
    assign=spatial.assignments(above,refs,[pid])
    hits=set(assign.values())
    f=[p for p in above if p["candidate"] not in assign]
    tgt=next(r for r in refs if r["lesion"]==target)
    compatible=max((c for c in points if spatial.errors(c,tgt)["eligible"]),
                   key=lambda p:float(p["score"]),default=None)
    return hits,f,compatible,assign


def fp_difference(raw,current,ref):
    if not raw or not current:
        return len(current),len(raw)
    dx,dy=[float(ref[k]) for k in ("sx","sy")]
    d=np.full((len(raw),len(current)),1e5)
    for i,a in enumerate(raw):
        for j,b in enumerate(current):
            dz=float(a["z_mm"])-float(b["z_mm"])
            dist=math.sqrt(((float(a["x"])-float(b["x"]))*dx)**2+((float(a["y"])-float(b["y"]))*dy)**2+dz**2)
            if abs(dz)<=8 and dist<=10:
                d[i,j]=dist
    a,b=linear_sum_assignment(d)
    same=int(np.sum(d[a,b]<1e5))
    return len(current)-same,len(raw)-same


def old_native(anchor):
    target=anchor["target"]
    arm=SLABS/"runs"/target/"detection/routine_four"
    locked=read(arm/"frozen.json")
    assert digest(arm/"primary.csv")==locked["primary_sha256"]
    readout=read(arm/"native"/anchor["case"]/"complete.json")
    assert digest(arm/"native"/anchor["case"]/"complete.json")==locked["native_receipt_sha256"]
    assert readout["source_sha256"]==locked["input_sha256"]
    path=arm/"native"/anchor["case"]/"liver_lesion_probability.nii.gz"
    assert digest(path)==readout["outputs_sha256"][path.name]
    return table(arm/"primary.csv"), path


def freeze(phase,anchors):
    receipt=read(ROOT/"admin"/(phase+"_inference_done.json"))
    assert receipt["count"]==len(anchors)*len(ARMS[phase])
    data,locks={},{}
    for alias,anchor in anchors.items():
        old.STUDY=RUNS/alias
        old.HERE=old.STUDY/"detection"
        old.PID=anchor["case"]
        raw=old.checked_archive("raw"),old.RAW/"inference"/old.PID/"liver_lesion_probability.nii.gz"
        data[alias]={"raw":raw,"native_routine":old_native(anchor)}
        for arm in ARMS[phase]:
            q=read(old.STUDY/"reconstruction"/arm/"qc.json")
            if not q["arm_pass"]:
                assert [alias,arm] in receipt["failed_image_gates"]
                data[alias][arm]=None
                continue
            rows=old.freeze_edited(arm)
            assert len(rows)==5
            folder=old.HERE/arm
            data[alias][arm]=(rows,folder/"native"/old.PID/"liver_lesion_probability.nii.gz")
            locks[f"{alias}/{arm}"]=digest(folder/"frozen.json")
    dump(ROOT/"admin"/(phase+"_candidates_frozen.json"),dict(candidates=locks,
                    utc=datetime.now(timezone.utc).isoformat(),threshold=THRESHOLD))
    return data


def main(phase):
    anchors=read(GPT/"admin/anchors.json")
    data=freeze(phase,anchors)
    official=table(BASE/"blind-astra-v1/results/reference.csv")
    outputs,lesion_rows,alarms=[],[],[]
    for alias,arms in data.items():
        anchor=anchors[alias]
        pid,target=anchor["case"],anchor["target"]
        refs=[dict(r,alias=pid) for r in official if r["case"]==pid]
        tgt=next(r for r in refs if r["lesion"]==target)
        manifest=read(RUNS/alias/"inputs/manifest.json")
        geom=read(Path(manifest["source_nifti"]).with_suffix(".json"))
        raw_hits,raw_fp,_,_=eval_arm(arms["raw"][0],refs,target)
        legacy=anchor["slab_control"]
        assert target not in raw_hits and len(raw_hits)==int(legacy["raw_tp"]) and len(raw_fp)==int(legacy["raw_fp"])
        for a,entry in arms.items():
            tag=dict(alias=alias,target=target,case=pid,arm=a,reference_count=len(refs))
            if entry is None:
                outputs.append(dict(**tag,qc_pass=0,target_hit="",target_top5_rank="",target_top5_score="",
                    local_max="",tp="",hit_ids="",new_ids="",lost_ids="",raw_fp=len(raw_fp),fp="",net_fp="",
                    new_fp_locations="",ceased_fp_locations=""))
                continue
            rows,prob=entry
            hits,fp,c,assign=eval_arm(rows,refs,target)
            n,d=fp_difference(raw_fp,fp,tgt)
            join=lambda x:"|".join(sorted(x))
            maxscore=maximum(prob,geom,tgt)
            if a in ("raw","native_routine"):
                key="raw" if a=="raw" else "hybrid"
                assert int(legacy[key+"_target_hit"])==int(target in hits)
                assert abs(float(legacy[key+"_target_local_max"])-maxscore)<1e-7
            outputs.append(dict(**tag,qc_pass=1,target_hit=int(target in hits),
                target_top5_rank=c["rank"] if c else "",target_top5_score=c["score"] if c else "",
                local_max=maxscore,tp=len(hits),hit_ids=join(hits),new_ids=join(hits-raw_hits),
                lost_ids=join(raw_hits-hits),raw_fp=len(raw_fp),fp=len(fp),net_fp=len(fp)-len(raw_fp),
                new_fp_locations=n,ceased_fp_locations=d))
            reverse={lesion:candidate for candidate,lesion in assign.items()}
            lesion_rows.extend(dict(**tag,finding=r["lesion"],diagnosis=r["diagnosis"],
                              matched=int(r["lesion"] in reverse),candidate=reverse.get(r["lesion"],"")) for r in refs)
            alarms.extend(dict(**tag,rank=int(c["rank"]),candidate=c["candidate_id"],instance=c["dicom_instance"],
                          x=c["x"],y=c["y"],z_mm=c["slice_z_mm"],score=c["score"],
                          called=int(float(c["score"])>=THRESHOLD),matched=assign.get(c["candidate_id"],""))
                          for c in rows)
    files={f"{phase}_逐灶对照.csv":outputs,f"{phase}_所有参考命中.csv":lesion_rows,f"{phase}_所有候选.csv":alarms}
    for name,rows in files.items():
        save(RES/name,rows)
    dump(RES/f"{phase}_complete.json",dict(files={n:digest(RES/n) for n in files},
                                        candidates_sha256=digest(ROOT/"admin"/(phase+"_candidates_frozen.json"))))
    for key in ("raw","native_routine",*ARMS[phase]):
        r=[x for x in outputs if x["arm"]==key]
        print(key, "hits",sum(int(v["target_hit"] or 0) for v in r),"valid",sum(v["qc_pass"] for v in r),
                   "fp",sum(int(v["fp"] or 0) for v in r),"local scores",[round(float(v["local_max"]),6) if v["qc_pass"] else None for v in r],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("phase",choices=ARMS)
    main(p.parse_args().phase)

"""Reapply frozen extractor and prior one-to-one spatial scoring independently for each hybrid."""
from importlib.util import spec_from_file_location, module_from_spec
from datetime import datetime, timezone

import nibabel as nib
import numpy as np

from common import (BASE, ROOT, RUNS, RAW_ATLAS, ROUTINE_ATLAS, LOW_CT, REFERENCE,
                    PREVIOUS, TARGETS, THRESHOLD, digest, load_json, read_csv, save_json, save_csv)

RES = ROOT / "results"


def import_file(name, path):
    spec = spec_from_file_location(name, path)
    obj = module_from_spec(spec)
    spec.loader.exec_module(obj)
    return obj


def as_candidate(row):
    return dict(row, alias=row["pid"], case=row["pid"], candidate=row["candidate_id"], z_mm=float(row["slice_z_mm"]))


def local_maximum(path, ref, scorer):
    scan = nib.load(path)
    geometry = load_json(LOW_CT / (ref["case"]+".json"))
    x,y,z = (float(ref[k]) for k in ("x","y","z_mm"))
    radius, z_tol = scorer.thresholds(ref)
    xx,yy = np.ogrid[:scan.shape[0],:scan.shape[1]]
    eligible = np.flatnonzero(abs(np.asarray(geometry["z_mm"])-z)<=z_tol)
    assert len(eligible)>0 and len(eligible) == eligible[-1]-eligible[0]+1
    box = np.asarray(scan.dataobj[:,:,eligible[0]:eligible[-1]+1])
    values = box[(xx-x)**2+(yy-y)**2 <= radius**2]
    return float(values.max())


def stage_inputs(legacy):
    staged = {}
    receipts = {}
    for target in TARGETS:
        trial = RUNS / target
        legacy.HERE = trial / "detection"
        legacy.STUDY = trial
        legacy.PID = target.split("_")[0]
        staged[target] = {
            "raw":legacy.checked_archive("raw"),
            "hybrid":legacy.freeze_edited("routine_four"),
            "routine":legacy.checked_archive("routine"),
        }
        assert all(len(v)==5 for v in staged[target].values())
        f = legacy.HERE/"routine_four/frozen.json"
        receipts[target]=digest(f)
    sealed = RES / "candidates_frozen.json"
    if sealed.exists():
        assert load_json(sealed)["hybrid_receipts_sha256"] == receipts
    else:
        save_json(sealed,dict(utc=datetime.now(timezone.utc).isoformat(),hybrid_receipts_sha256=receipts,
                              threshold=THRESHOLD, extractor_received_reference_positions=False))
    return staged


def match_arm(arm, rows, refs, target, scorer):
    pts = [as_candidate(row) for row in rows]
    above = [c for c in pts if float(c["score"])>=THRESHOLD]
    pid = refs[0]["case"]
    paired = scorer.assignments(above, refs, [pid])
    inv = {gid:cid for cid,gid in paired.items()}
    lesion_rows = []
    for ref in refs:
        lesion = ref["lesion"]
        best = max((p for p in pts if scorer.errors(p,ref)["eligible"]),
                   key=lambda p:float(p["score"]), default=None)
        matched = inv.get(lesion,"")
        e = scorer.errors(next(p for p in above if p["candidate"]==matched),ref) if matched else None
        lesion_rows.append(dict(target=target,case=pid,arm=arm,lesion=lesion,reference_type=ref["diagnosis"],
                           reference_key_instance=int(ref["instance"]),is_target=int(target==lesion),
                           hit=int(lesion in inv),matched_candidate=matched,
                           matched_3d_error_mm=round(e["distance_3d_mm"],5) if e else "",
                           eligible_top5_rank=int(best["rank"]) if best else "",
                           eligible_top5_score=float(best["score"]) if best else ""))
    alarms = [dict(target=target,case=pid,arm=arm,candidate=p["candidate"],rank=int(p["rank"]),
                   source=p["source"],score=float(p["score"]),instance=int(p["dicom_instance"]),
                   x=p["x"],y=p["y"],z_mm=p["z_mm"],called=int(p in above),matched=paired.get(p["candidate"],""))
              for p in pts]
    missed = {r["lesion"] for r in refs}-set(inv)
    return (set(inv), len(above)-len(inv), missed, lesion_rows, alarms)


def main():
    legacy = import_file("frozen_L143_baseline",BASE/"astra-gptimage-paired-pilot-v1/detection/assess.py")
    scorer = import_file("unchanged_atlas_spatial_match",RAW_ATLAS/"evaluation/score_atlas.py")
    assert legacy.T == THRESHOLD
    assert load_json(PREVIOUS/"detection/all.json")["threshold"] == THRESHOLD
    staged = stage_inputs(legacy)
    refs = read_csv(REFERENCE)
    output_rows, per_lesion, candidate_rows = [], [], []
    for target in TARGETS:
        trial = RUNS / target
        qc = load_json(trial/"reconstruction/routine_four/qc.json")
        pid = qc["case"]
        case_refs = [dict(r,alias=pid) for r in refs if r["case"]==pid]
        reference = next(r for r in case_refs if r["lesion"]==target)
        assert qc["reference_key_instance"]==int(reference["instance"])
        arm_results = {}
        scopes = {"raw":RAW_ATLAS/"inference"/pid,
                  "hybrid":trial/"detection/routine_four/native"/pid, "routine":ROUTINE_ATLAS/"inference"/pid}
        for arm,rows in staged[target].items():
            hits,fp,_,details,alarms = match_arm(arm,rows,case_refs,target,scorer)
            aim = next(d for d in details if d["is_target"])
            local = local_maximum(scopes[arm]/"liver_lesion_probability.nii.gz", reference, scorer)
            per_lesion.extend(details)
            candidate_rows.extend(alarms)
            arm_results[arm]=(hits,fp,aim,local)
        ld,hl,rd = (arm_results[k] for k in ("raw","hybrid","routine"))
        new, lost, kept = hl[0]-ld[0], ld[0]-hl[0], ld[0]&hl[0]
        assert len(new)+len(kept)==len(hl[0]) and len(lost)+len(kept)==len(ld[0])
        output_rows.append(dict(
            target=target,case=pid,reference_key_instance=qc["reference_key_instance"],
            replaced_instances="|".join(map(str,qc["replaced_instances"])),
            source_planes=qc["total_planes"],unchanged_planes=qc["unchanged_plane_count"],
            reference_count=len(case_refs),threshold=THRESHOLD,
            raw_tp=len(ld[0]),hybrid_tp=len(hl[0]),routine_tp=len(rd[0]),
            raw_target_hit=ld[2]["hit"],hybrid_target_hit=hl[2]["hit"],routine_target_hit=rd[2]["hit"],
            raw_target_top5_score=ld[2]["eligible_top5_score"], hybrid_target_top5_score=hl[2]["eligible_top5_score"],
            routine_target_top5_score=rd[2]["eligible_top5_score"],
            raw_target_local_max=ld[3],hybrid_target_local_max=hl[3],routine_target_local_max=rd[3],
            hybrid_target_3d_error_mm=hl[2]["matched_3d_error_mm"],
            raw_fp=ld[1],hybrid_fp=hl[1],routine_fp=rd[1],hybrid_fp_change=hl[1]-ld[1],
            raw_hit_ids="|".join(sorted(ld[0])), hybrid_hit_ids="|".join(sorted(hl[0])),
            routine_hit_ids="|".join(sorted(rd[0])),
            newly_detected="|".join(sorted(new)),lost="|".join(sorted(lost)),kept="|".join(sorted(kept))))
    files = {"逐目标四层对照.csv":output_rows, "整卷逐灶对照.csv":per_lesion, "所有固定候选.csv":candidate_rows}
    for filename,rows in files.items():
        save_csv(RES/filename,rows)
    save_json(RES/"scoring_complete.json",dict(
        frozen_sha256=digest(RES/"candidates_frozen.json"), reference_sha256=digest(REFERENCE),
        scoring_rule_sha256=digest(RAW_ATLAS/"evaluation/score_atlas.py"),
        threshold=THRESHOLD, targets=list(TARGETS), treatments=len(output_rows),
        matched_targets=sum(not r["raw_target_hit"] and r["hybrid_target_hit"] for r in output_rows),
        tables={filename:digest(RES/filename) for filename in files}))
    print(*output_rows, sep="\n",flush=True)


if __name__ == "__main__":
    main()

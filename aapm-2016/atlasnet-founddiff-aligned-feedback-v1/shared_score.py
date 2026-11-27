"""Freeze one shared candidate pool and evaluate historic top-5 plus descriptive FROC."""
import argparse
from pathlib import Path
from collections import defaultdict
from functools import lru_cache

import nibabel as nib
import numpy as np
from scipy.optimize import linear_sum_assignment

from shared_common import ARMS,BASE,CHECKPOINTS,LOCK,MODEL,OUT,TCIA,THRESHOLD,WIDE,cohorts,csv_rows,locate,protocol,read,save,sha,write_rows
from cap_score import imp,maximum,spatial
from tcia_localize import fetch_frames

CANDIDATE=LOCK/"candidates/extract.py"


@lru_cache(maxsize=64)
def stored_geometry(case):
    src=locate(case)
    proof=read(src/"pair_verified.json")
    frames=fetch_frames(src,proof["series_uids"]["routine"]["uid"])
    g=dict(case=case,z_mm=[z for z,_ in frames],instance=[i for _,i in frames])
    return g


def geometry(case,volume,group):
    g=stored_geometry(case)
    assert len(g["z_mm"])==volume.shape[2]
    return g


def refs(case,volume):
    path=OUT/"results"/(case+"_geometry.csv")
    if not path.is_file():
        path=TCIA/"results"/(case+"_截图定位核验.csv")
    records=csv_rows(path) if path.is_file() else []
    sx,sy=map(float,volume.header.get_zooms()[:2])
    return [dict(r,alias=case,x=float(r["native_x"]),y=float(r["native_y"]),z_mm=float(r["z_mm"]),
                 radius=float(r["workbook_radius"]),sx=sx,sy=sy) for r in records if r["matched"]=="True"],records


def source(case,arm,group):
    if group=="train" and arm in ("founddiff","routine","scope","scope-L229_1"):
        f=locate(case)/(arm+".nii")
        d=TCIA/"runs"/arm/case
        if not (d/"complete.json").is_file():
            d=OUT/"runs"/arm/case
    else:
        d=OUT/"runs"/arm/case
        f=OUT/"inputs"/arm/(case+".nii")
    return f,d


def freeze(case,arm,group):
    cache=OUT/"admin"/"wide_candidates"/arm/(case+".json")
    f,d=source(case,arm,group)
    if not (d/"complete.json").is_file():
        return
    receipt=read(d/"complete.json")
    expected=read(LOCK/"inference/L143/complete.json")
    keys=("model_sha256","patch_size","configuration","mirror_axes","gaussian","tile_step_size","logit_dtype","cuda_autocast","versions")
    assert all(receipt[k]==expected[k] for k in keys)
    volumes=[d/n for n in ("segmentation.nii.gz","liver_lesion_probability.nii.gz")]
    if cache.is_file():
        answer=read(cache)
        assert answer["readout"]==sha(d/"complete.json")
        return answer["points"]
    assert sha(f)==receipt["source_sha256"]
    assert all(sha(p)==receipt["outputs_sha256"][p.name] for p in volumes)
    assert sha(CANDIDATE)==read(CANDIDATE.with_name("frozen.json"))["files"]["extract.py"]
    extractor=imp("shared_signed_extractor",CANDIDATE)
    ct=nib.load(f)
    inputs=[nib.load(p) for p in volumes]
    assert all(i.shape==ct.shape and np.allclose(i.affine,ct.affine,rtol=0,atol=1e-4) for i in inputs)
    g=geometry(case,ct,group)
    arr=[np.asanyarray(i.dataobj).T for i in inputs]
    labels=read(extractor.DATASET)["labels"]
    points,_=extractor.extract_arrays(case,*arr,ct.affine,g,labels,WIDE)
    old,_=extractor.extract_arrays(case,*arr,ct.affine,g,labels,5)
    assert points[:5]==old
    wide=[dict(r,alias=case,case=case,candidate=r["candidate_id"],z_mm=r["slice_z_mm"]) for r in points]
    assert len(wide)==WIDE
    save(cache,dict(case=case,arm=arm,readout=sha(d/"complete.json"),points=wide,unified_candidate_limit=WIDE))
    return wide


def describe(case,arm,group,points):
    f,d=source(case,arm,group)
    ct=nib.load(f)
    targets,raw=refs(case,ct)
    g=geometry(case,ct,group)
    matched={}
    for k in (5,WIDE):
        selected=[p for p in points[:k] if p["score"]>=THRESHOLD]
        hits=spatial.assignments(selected,targets,[case])
        matched[k]=(set(hits.values()),len(selected)-len(hits))
    events=[]
    p=d/"liver_lesion_probability.nii.gz"
    volume=np.asanyarray(nib.load(p).dataobj) if targets else None
    zs=np.asarray(g["z_mm"])
    for lesion in targets:
        target=lesion["lesion"]
        best=max((x for x in points if spatial.errors(x,lesion)["eligible"]),key=lambda x:x["score"],default=None)
        radius,depth=spatial.thresholds(lesion)
        px,py=lesion["x"],lesion["y"]
        x0,x1=max(0,int(np.ceil(px-radius))),min(volume.shape[0],int(np.floor(px+radius))+1)
        y0,y1=max(0,int(np.ceil(py-radius))),min(volume.shape[1],int(np.floor(py+radius))+1)
        xx,yy=np.ogrid[x0:x1,y0:y1]
        disk=(xx-px)**2+(yy-py)**2<=radius**2
        layers=np.flatnonzero(np.abs(zs-lesion["z_mm"])<=depth)
        local=volume[x0:x1,y0:y1,layers[0]:layers[-1]+1]
        events.append(dict(case=case,arm=arm,lesion=target,diagnosis=lesion["diagnosis"],
                  hit_top5=int(target in matched[5][0]),hit_top50=int(target in matched[WIDE][0]),
                  best_eligible_rank=best["rank"] if best else "",best_eligible_score=best["score"] if best else "",
                  native_probability_in_annotation=float(local[disk].max())))
    summary=dict(case=case,arm=arm,clinical_rows=len(raw),verified=len(targets),
              known_metastases=sum(r["diagnosis"]=="Cancer (metastasis)" for r in targets),
              top5_hits=len(matched[5][0]),top5_metastases=sum(q["hit_top5"] for q in events if q["diagnosis"]=="Cancer (metastasis)"),
              top5_unmatched=matched[5][1],top50_hits=len(matched[WIDE][0]),
              top50_metastases=sum(q["hit_top50"] for q in events if q["diagnosis"]=="Cancer (metastasis)"),
              top50_unmatched=matched[WIDE][1],top5_hit_ids="|".join(sorted(matched[5][0])))
    return summary,events,targets


def curve(pack):
    # Precompute geometric eligibility once; thresholding does not alter the geometry.
    eligible={}
    for case,(points,gt) in pack.items():
        if gt:
            c=np.array([[spatial.errors(p,r)["normalized_cost"] if spatial.errors(p,r)["eligible"] else 1.e6 for r in gt] for p in points])
        else:
            c=np.empty((len(points),0))
        eligible[case]=(np.asarray([p["score"] for p in points]),c,
                        np.asarray([r["diagnosis"]=="Cancer (metastasis)" for r in gt],dtype=bool))
    thresholds=sorted({1.000001,THRESHOLD,0.,*(float(p["score"]) for pts,_ in pack.values() for p in pts)},reverse=True)
    count=sum(v[2].sum() for v in eligible.values())
    rows=[]
    for thr in thresholds:
        alarms=0
        true=0
        for score,c,labels in eligible.values():
            keep=score>=thr
            a,b=linear_sum_assignment(c[keep])
            proper=c[keep][a,b]<1.e6
            true+=int(labels[b[proper]].sum())
            alarms+=int(keep.sum())-int(proper.sum())
        rows.append(dict(threshold=thr,cases=len(pack),metastases_total=int(count),metastases_found=true,
                        sensitivity=true/count if count else "",unmatched_per_case=alarms/len(pack)))
    return rows


def run(group):
    protocol()
    if group=="train":
        batches=[("L229",["founddiff","routine","scope","scope-L229_1","joint",
                 *[f"{arm}_{s}" for arm in ARMS for s in CHECKPOINTS],
                 "fidelity_match_response","fidelity_match_features","constrained_300"]),
                 ("L175",["founddiff","routine","scope"]),("L071",["founddiff","routine"])]
    else:
        batches=[(c,["founddiff","fidelity_300","fidelity_time","response_300","features_300","constrained_300"]) for c in cohorts()["validation"]]
    sums=[]
    details=[]
    bundles=defaultdict(dict)
    for case,arms in batches:
        for arm in arms:
            points=freeze(case,arm,group)
            if points:
                s,d,r=describe(case,arm,group,points)
                sums.append(s)
                details.extend(d)
                bundles[arm][case]=(points,r)
                print(case,arm,s["top5_hit_ids"],s["top50_metastases"],flush=True)
    write_rows(OUT/"results"/(group+"_whole.csv"),sums)
    write_rows(OUT/"results"/(group+"_per_lesion.csv"),details)
    for arm,pack in bundles.items():
        write_rows(OUT/"results"/(group+"_froc_"+arm+".csv"),curve(pack))
        if group=="train":
            for case,data in pack.items():
                write_rows(OUT/"results"/(case+"_froc_"+arm+".csv"),curve({case:data}))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("group",choices=("train","validation"))
    run(p.parse_args().group)

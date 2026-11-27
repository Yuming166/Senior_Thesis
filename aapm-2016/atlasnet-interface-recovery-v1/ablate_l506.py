"""Materialize targeted interface ablations and run the unchanged detector."""
from concurrent.futures import ThreadPoolExecutor
from collections import deque
from pathlib import Path
import time

import numpy as np
import nibabel as nib

from common import GPT,ROOT,RES,RUNS,SLABS,digest,dump,read,save,table
from infer import task,cards,log
import score

ALIAS="M02"
ARMS=("continuous_both","continuous_clip","continuous_taper")


def prepare(trial,meta,anchor):
    source=nib.load(meta["source_nifti"])
    ref=SLABS/"runs"/anchor["target"]/"reconstruction/routine_four/ct"/(anchor["case"]+".nii")
    assert digest(ref)==read(ref.parent.parent/"qc.json")["output_sha256"]
    routine=nib.load(ref)
    assert np.array_equal(source.affine,routine.affine)
    ld=np.asarray(source.dataobj,dtype=np.float32)
    fd=np.asarray(routine.dataobj,dtype=np.float32)
    z=[p["z_index"] for p in meta["panels"]]
    cropped_ld,cropped_fd=ld[:,:,z],fd[:,:,z]
    taper=np.clip(np.minimum(cropped_ld+20.,160.-cropped_ld)/5.,0.,1.)
    clipped=np.clip(cropped_fd,-20.,160.)-np.clip(cropped_ld,-20.,160.)
    entries=dict(zip(ARMS,(taper*clipped,clipped,taper*(cropped_fd-cropped_ld)),strict=True))
    for name,residual in entries.items():
        a=ld.copy()
        a[:,:,z]+=residual
        folder=trial/"reconstruction"/name/"ct"
        folder.mkdir(parents=True,exist_ok=True)
        image=nib.Nifti1Image(a,source.affine,source.header.copy())
        image.set_data_dtype(np.float32)
        for fetch,store in [(source.get_qform,image.set_qform),(source.get_sform,image.set_sform)]:
            aff,code=fetch(coded=True)
            store(aff,int(code))
        iso=folder/(anchor["case"]+".nii")
        stage=folder/"tmp.nii"
        nib.save(image,stage)
        validation=nib.load(stage)
        assert np.array_equal(validation.affine,source.affine)
        actual=np.asanyarray(validation.dataobj)
        assert np.array_equal(a,actual)
        changed=np.flatnonzero(np.any(actual!=ld,axis=(0,1))).tolist()
        assert changed==sorted(z)
        if iso.exists():
            assert digest(iso)==digest(stage)
            stage.unlink()
        else:
            stage.replace(iso)
        dump(folder.parent/"qc.json",dict(case=anchor["case"],arm_pass=True,volume=str(iso),
                                    volume_sha256=digest(iso),changed_planes=changed))


def infer():
    q=deque((ALIAS,name) for name in ARMS)
    running,exporting={},{}
    with ThreadPoolExecutor(max_workers=3) as g, ThreadPoolExecutor(max_workers=3) as e:
        while q or running or exporting:
            for j,(n,f) in list(running.items()):
                if f.done():
                    f.result()
                    del running[j]
                    exporting[j]=e.submit(task,j,"export",None)
                    log(j,"native export")
            for j,f in list(exporting.items()):
                if f.done():
                    f.result()
                    del exporting[j]
                    log(j,"complete")
            for n in cards({n for n,f in running.values()}):
                if not q:break
                j=q.popleft()
                running[j]=(n,g.submit(task,j,"infer",n))
                log(j,f"GPU {n}")
            if q or running or exporting:time.sleep(2)


def score_and_report(trial,meta,anchor):
    score.old.STUDY=trial
    score.old.HERE=trial/"detection"
    score.old.PID=anchor["case"]
    data={a:score.old.freeze_edited(a) for a in ARMS}
    dump(ROOT/"admin/l506-ablation-candidates.json",{a:digest(score.old.HERE/a/"frozen.json") for a in ARMS})
    gt=[dict(r,alias=anchor["case"]) for r in table(score.BASE/"blind-astra-v1/results/reference.csv")
        if r["case"]==anchor["case"]]
    target=next(r for r in gt if r["lesion"]==anchor["target"])
    geo=read(Path(meta["source_nifti"]).with_suffix(".json"))
    rows=[{k:r[k] for k in ("arm","target_hit","tp","fp","hit_ids","target_top5_rank","target_top5_score","local_max")}
          for r in table(RES/"interface_逐灶对照.csv") if r["alias"]==ALIAS]
    for a,c in data.items():
        hits,fp,pos,_=score.eval_arm(c,gt,anchor["target"])
        prob=trial/"detection"/a/"native"/anchor["case"]/"liver_lesion_probability.nii.gz"
        local=score.maximum(prob,geo,target)
        rows.append(dict(arm=a,target_hit=int(anchor["target"] in hits),tp=len(hits),fp=len(fp),
                         hit_ids="|".join(sorted(hits)),target_top5_rank=pos["rank"] if pos else "",
                         target_top5_score=pos["score"] if pos else "",local_max=local))
    save(RES/"L506_2接口组件复核.csv",rows)
    for row in rows:print(row,flush=True)


if __name__=="__main__":
    checks=table(RES/"interface_逐灶对照.csv")
    assert [(r["alias"],r["target"]) for r in checks if r["arm"]=="routine_raster" and r["target_hit"]=="0"]==[(ALIAS,"L506_2")]
    dirs=RUNS/ALIAS
    inputs=read(dirs/"inputs/manifest.json")
    detail=read(GPT/"admin/anchors.json")[ALIAS]
    prepare(dirs,inputs,detail)
    infer()
    score_and_report(dirs,inputs,detail)

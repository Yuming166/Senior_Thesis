"""Counterfactual on the same HU predictions with the original window taper removed."""
from pathlib import Path

import nibabel as nib
import numpy as np
import torch

from common import BASE,GPT,ROOT,RES,RUNS,digest,dump,read,save,table
import recover
import ablate_l506
import score

ALIAS="M02"
ARMS=("mean_full_hu","diff_full_hu")


@torch.inference_mode()
def prepare(trial,meta,pid):
    source=Path(meta["source_nifti"])
    assert digest(source)==meta["source_sha256"]
    before=nib.load(source)
    values=np.asarray(before.dataobj,dtype=np.float32)
    net=recover.model.load_for(pid,"cpu")
    rebuilt={a:values.copy() for a in ARMS}
    old_qc={a:read(trial/"reconstruction"/b/"qc.json") for a,b in zip(ARMS,("mean_hu","diff_hu"),strict=True)}
    for p in meta["panels"]:
        z=p["z_index"]
        q=torch.from_numpy(np.stack([values[:,:,i] for i in (z-1,z,z+1)])[None]).contiguous(memory_format=torch.channels_last)
        m,_=net.cond(q)
        m=q[:,1:2]+50*m
        rng=np.random.default_rng(100000*int(pid[1:])+z)
        eps=torch.from_numpy(rng.standard_normal((1,1,*values.shape[:2]),dtype=np.float32))
        d=recover.model.synth(net,q,eps)
        ld=values[:,:,z]
        taper=np.clip(np.minimum(ld+20.,160.-ld)/5.,0.,1.)
        for arm,pred in zip(ARMS,(m,d),strict=True):
            image=pred[0,0].numpy()
            original=np.asarray(nib.load(old_qc[arm]["volume"]).dataobj[:,:,z])
            assert np.allclose(ld+taper*(image-ld),original,atol=1e-4,rtol=0)
            rebuilt[arm][:,:,z]=image
    for arm,a in rebuilt.items():
        folder=trial/"reconstruction"/arm/"ct"
        folder.mkdir(parents=True,exist_ok=True)
        vol=nib.Nifti1Image(a,before.affine,before.header.copy())
        vol.set_data_dtype(np.float32)
        for fetch,store in [(before.get_qform,vol.set_qform),(before.get_sform,vol.set_sform)]:
            offset,code=fetch(coded=True)
            store(offset,int(code))
        final=folder/(pid+".nii")
        stage=folder/"tmp.nii"
        nib.save(vol,stage)
        check=nib.load(stage)
        saved=np.asarray(check.dataobj)
        assert np.array_equal(saved,a) and np.array_equal(check.affine,before.affine)
        assert set(np.flatnonzero(np.any(saved!=values,axis=(0,1))).tolist())=={p["z_index"] for p in meta["panels"]}
        if final.exists():
            assert digest(stage)==digest(final)
            stage.unlink()
        else:
            stage.replace(final)
        dump(folder.parent/"qc.json",{**old_qc[arm],"volume":str(final),"volume_sha256":digest(final),
                "normalization":"native prediction copied to the four planes without low-dose window taper",
                "retaper_matches_archived":True})


def evaluate(trial,meta,pid,target):
    score.old.STUDY=trial
    score.old.HERE=trial/"detection"
    score.old.PID=pid
    candidates={a:score.old.freeze_edited(a) for a in ARMS}
    dump(ROOT/"admin/l506-untapered-candidates.json",{a:digest(score.old.HERE/a/"frozen.json") for a in ARMS})
    refs=[dict(r,alias=pid) for r in table(BASE/"blind-astra-v1/results/reference.csv") if r["case"]==pid]
    official=next(r for r in refs if r["lesion"]==target)
    geo=read(Path(meta["source_nifti"]).with_suffix(".json"))
    keys=("arm","target_hit","tp","fp","hit_ids","target_top5_rank","target_top5_score","local_max","new_fp_locations","ceased_fp_locations")
    archived=table(RES/"recovery_逐灶对照.csv")
    rows=[{key:r[key] for key in keys} for r in archived if r["target"]==target]
    _,raw_fp,_,_=score.eval_arm(score.old.checked_archive("raw"),refs,target)
    for a,c in candidates.items():
        path=trial/"detection"/a/"native"/pid/"liver_lesion_probability.nii.gz"
        hits,fp,s,_=score.eval_arm(c,refs,target)
        new,gone=score.fp_difference(raw_fp,fp,official)
        rows.append(dict(arm=a,target_hit=int(target in hits),tp=len(hits),fp=len(fp),
                         hit_ids="|".join(sorted(hits)),target_top5_rank=s["rank"] if s else "",
                         target_top5_score=s["score"] if s else "",local_max=score.maximum(path,geo,official),
                         new_fp_locations=new,ceased_fp_locations=gone))
    save(RES/"L506_2原生恢复去回写权重.csv",rows)
    for r in rows:print(r,flush=True)


if __name__=="__main__":
    trial=RUNS/ALIAS
    m=read(trial/"inputs/manifest.json")
    details=read(GPT/"admin/anchors.json")[ALIAS]
    assert details["target"]=="L506_2"
    prepare(trial,m,details["case"])
    ablate_l506.ARMS=ARMS
    ablate_l506.infer()
    evaluate(trial,m,details["case"],details["target"])

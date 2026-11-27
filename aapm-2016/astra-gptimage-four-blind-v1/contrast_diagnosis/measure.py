"""Fixed-location post hoc audit of generated slabs and exact routine-reference replacement."""
from pathlib import Path
from hashlib import file_digest
import csv
import json

import numpy as np
import nibabel as nib
from scipy.ndimage import gaussian_filter

DIAG=Path(__file__).resolve().parent
EXP=DIAG.parent
BASE=EXP.parent
FD=BASE/"atlasnet-slab-reference-five-v1"
METRICS=("signed_gap","absolute_gap","gap_over_rim_dispersion","rim_highpass_mad",
         "smoothed_ncc_to_routine","atlas_local_max")


def read(path):
    with path.open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))


def save(path,rows):
    with path.open("w",encoding="utf-8-sig",newline="") as f:
        wr=csv.DictWriter(f,fieldnames=rows[0],lineterminator="\n")
        wr.writeheader()
        wr.writerows(rows)


def sha(path):
    with path.open("rb") as f:
        return file_digest(f,"sha256").hexdigest()


def load(path):
    return json.loads(path.read_text())


def mad(arr):
    return float(1.4826*np.median(np.abs(arr-np.median(arr))))


def statistics(img,routine,core,ring,shape):
    c,r=(float(np.median(img[m])) for m in (core,ring))
    sigma=mad(img[ring])
    hf=mad((img-gaussian_filter(img,1.5))[ring])
    a,b=(gaussian_filter(v,2)[shape] for v in (routine,img))
    ncc=float(np.corrcoef(a,b)[0,1])
    assert sigma>0 and np.isfinite(ncc)
    return dict(core_median=c,ring_median=r,signed_gap=r-c,absolute_gap=abs(r-c),
                rim_dispersion=sigma,gap_over_rim_dispersion=abs(r-c)/sigma,
                rim_highpass_mad=hf,smoothed_ncc_to_routine=ncc)


def audit(alias,ref,attempts,control):
    target,pid=ref["lesion"],ref["case"]
    trial=EXP/"runs"/alias
    meta=load(trial/"inputs/manifest.json")
    rawfile=Path(meta["source_nifti"])
    assert sha(rawfile)==meta["source_sha256"]
    raw=nib.load(rawfile)
    full=nib.load(BASE/"detectors-full-v1/ct"/f"{pid}.nii")
    hybrid=nib.load(FD/"runs"/target/"reconstruction/routine_four/ct"/f"{pid}.nii")
    mask=nib.load(BASE/"feedback-study-v2/whole/organ"/f"{pid}.nii.gz")
    assert all(i.shape==raw.shape and np.allclose(i.affine,raw.affine,atol=1e-4,rtol=0)
               for i in (full,hybrid,mask))
    versions={"raw":(raw,float(control["raw_target_local_max"]),bool(control["raw_target_top5_score"])),
              "routine_slab":(hybrid,float(control["hybrid_target_local_max"]),True)}
    for row in attempts:
        if row["alias"]!=alias:continue
        assert row["status"]=="qc_pass"
        qc=load(trial/"reconstruction"/row["variant"]/"qc.json")
        volume=Path(qc["volume"])
        assert sha(volume)==qc["volume_sha256"]
        versions[row["variant"]]=(nib.load(volume),float(row["target_local_max"]),bool(row["target_top5_score"]))
    geo=load(rawfile.with_suffix(".json"))
    x,y,R,sx,sy=(float(ref[k]) for k in ("x","y","radius","sx","sy"))
    a,b=np.ogrid[:raw.shape[0],:raw.shape[1]]
    px=np.hypot(a-x,b-y)
    mm=np.hypot((a-x)*sx,(b-y)*sy)
    core,ring=px<=.5*R,(px>=R)&(px<=1.5*R)
    core_mm,ring_mm=mm<=5,(mm>=14)&(mm<=19)
    rows,coverage=[],[]
    for p in meta["panels"]:
        z,inst=p["z_index"],p["dicom_instance"]
        delta=inst-int(ref["instance"])
        assert geo["instance"][z]==inst
        routine=np.asarray(full.dataobj[:,:,z],dtype=np.float32)
        assert np.array_equal(routine,np.asarray(hybrid.dataobj[:,:,z]))
        liv=np.asarray(mask.dataobj[:,:,z])>0
        variants=[("old_radius",core,ring),("liver_radius",core,ring&liv),
                  ("liver_fixed_mm",core_mm,ring_mm&liv)]
        shape=(px<=1.5*R)&liv
        coverage.append(dict(target=target,instance=inst,offset=delta,core_liver=float(liv[core].mean()),
                             ring_liver=float(liv[ring].mean()),ring_fixed_liver=float(liv[ring_mm].mean())))
        for name,(vol,score,top) in versions.items():
            img=np.asarray(vol.dataobj[:,:,z],dtype=np.float32)
            for method,disk,rim in variants:
                assert rim.sum()>=30
                s=statistics(img,routine,disk,rim,shape)
                rows.append(dict(target=target,alias=alias,case=pid,instance=inst,offset=delta,arm=name,method=method,
                        core_pixels=int(disk.sum()),ring_pixels=int(rim.sum()),**s,atlas_local_max=score,atlas_in_top5=int(top)))
    return rows,coverage


def main():
    frozen=load(EXP/"results/complete.json")
    assert all(sha(EXP/"results"/p)==digest for p,digest in frozen["hashes"].items())
    assert sha(EXP/"admin/candidates_frozen.json")==frozen["candidates_frozen_sha256"]
    refs={r["lesion"]:r for r in read(BASE/"blind-astra-v1/results/reference.csv")}
    attempts=read(EXP/"results/逐次生成和检测.csv")
    controls={r["target"]:r for r in read(FD/"results/逐目标四层对照.csv")}
    slots={r["alias"]:r["target"] for r in attempts}
    all_rows,geometry=[],[]
    for alias,target in slots.items():
        r,g=audit(alias,refs[target],attempts,controls[target])
        all_rows.extend(r)
        geometry.extend(g)
    save(DIAG/"四灶逐层局部对比度.csv",all_rows)
    save(DIAG/"ROI覆盖核验.csv",geometry)
    overview=[]
    for method in ("old_radius","liver_radius","liver_fixed_mm"):
        for target in sorted(slots.values()):
            sub=[r for r in all_rows if r["method"]==method and r["target"]==target and r["offset"]==0]
            raw=next(r for r in sub if r["arm"]=="raw")
            fd=next(r for r in sub if r["arm"]=="routine_slab")
            gen=[r for r in sub if r["arm"] not in ("raw","routine_slab")]
            assert len(gen)==4
            out=dict(target=target,method=method,key_instance=raw["instance"])
            for m in METRICS:
                out.update({m+"_raw":raw[m],m+"_min_gen":min(r[m] for r in gen),
                            m+"_max_gen":max(r[m] for r in gen),m+"_fd":fd[m]})
            out["best_atlas_variant"]=max(gen,key=lambda r:r["atlas_local_max"])["arm"]
            overview.append(out)
            print(method,target,":",*[ (m,[round(out[m+"_"+k],3) for k in ("raw","min_gen","max_gen","fd")])
                                        for m in METRICS if m!="absolute_gap"])
    save(DIAG/"关键层对比度和模型响应汇总.csv",overview)


if __name__=="__main__":
    main()

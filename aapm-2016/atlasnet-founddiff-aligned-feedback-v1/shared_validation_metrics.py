"""Measure actual native intensity/structure differences and comparable alarm-budget recall."""
import nibabel as nib
import numpy as np

from shared_common import MODEL,OUT,cohorts,csv_rows,locate,protocol,read,sha,write_rows
from shared_score import refs


def endpoints():
    protocol()
    patients=cohorts()["validation"]
    image=[]
    regional=[]
    for case in patients:
        native=locate(case)
        rm=native/"routine.nii"
        assert sha(rm)==read(native/"pair_verified.json")["archive_sha256"]["routine"]
        official=nib.load(rm)
        reference=official.get_fdata(dtype=np.float32)
        foundation=nib.load(native/"founddiff.nii")
        base_volume=foundation.get_fdata(dtype=np.float32)
        mask_path=OUT/"runs"/"founddiff"/case/"segmentation.nii.gz"
        if not mask_path.is_file():
            continue
        liver=np.isin(np.asanyarray(nib.load(mask_path).dataobj),read(MODEL/"dataset.json")["labels"]["liver"])
        reference_vox=liver[:,:,1:]&liver[:,:,:-1]
        annotations,_=refs(case,official)
        real_met=[r for r in annotations if r["diagnosis"]=="Cancer (metastasis)"]
        mesh=[]
        for r in real_met:
            x,y,z=[float(r[v]) for v in ("x","y","native_z")]
            base=tuple(int(round(v)) for v in (x,y,z))
            sx,sy=map(float,[r["sx"],r["sy"]])
            extent=int(round(16/min(sx,sy)))
            box=(slice(max(0,base[0]-extent),min(512,base[0]+extent+1)),
                 slice(max(0,base[1]-extent),min(512,base[1]+extent+1)),
                 slice(max(0,base[2]-1),min(reference.shape[-1],base[2]+2)))
            xx,yy=np.ogrid[box[0].start:box[0].stop,box[1].start:box[1].stop]
            ds=np.hypot((xx-x)*sx,(yy-y)*sy)
            radius=float(r["radius"])*min(sx,sy)
            core=np.broadcast_to((ds<=max(1.5,min(4,.65*radius)))[:,:,None],reference[box].shape)
            ring=(ds>=radius+2)&(ds<=radius+7)
            ring=ring[:,:,None]&liver[box]
            mesh.append((r,box,core,ring))
        for name in ("founddiff","fidelity_time","response_300","features_300"):
            path=(native/"founddiff.nii") if name=="founddiff" else (OUT/"inputs"/name/(case+".nii"))
            if not path.is_file():
                continue
            record=read(path.with_suffix(".json"))
            assert sha(path)==record["sha256"]
            ct=foundation if name=="founddiff" else nib.load(path)
            assert ct.shape==official.shape and np.array_equal(ct.affine,official.affine)
            arr=ct.get_fdata(dtype=np.float32)
            diff=arr-reference
            edge_diff=np.diff(diff,axis=-1)
            image.append(dict(case=case,arm=name,liver_voxels=int(liver.sum()),liver_hu_mae=float(np.abs(diff[liver]).mean()),
                           liver_slice_gradient_hu_mae=float(np.abs(edge_diff[reference_vox]).mean()),
                           additional_application_seconds=record.get("anatomy_gated_application_seconds","")))
            for r,box,core,ring in mesh:
                o=arr[box]
                rd=reference[box]
                d=diff[box]
                contrast=lambda im: float(np.median(im[core])-np.median(im[ring])) if ring.sum()>5 else None
                regional.append(dict(case=case,arm=name,lesion=r["lesion"],actual_core_hu_mae=float(np.abs(d[core]).mean()),
                     background_hu_mae=float(np.abs(d[ring]).mean()) if ring.sum()>5 else "",
                     center_background_hu=contrast(o),routine_center_background_hu=contrast(rd),
                     core_voxels=int(core.sum()),ring_voxels=int(ring.sum()),
                     core_fraction_in_automatic_liver=float(liver[box][core].mean()),
                     core_fraction_modified=float((o[core]!=base_volume[box][core]).mean()),
                     core_mean_absolute_hu_change=float(np.abs(o[core]-base_volume[box][core]).mean())))
    write_rows(OUT/"results/验证集整肝结构误差.csv",image)
    write_rows(OUT/"results/验证集转移灶局部结构.csv",regional)
    return len(image)


def operating():
    expected=cohorts()["validation"]
    out=[]
    clinic=read(OUT/"admin/validation_geometry.json")
    known=sum(int(s.get("metastases_verified",0)) for s in clinic.values())
    for file in sorted((OUT/"results").glob("validation_froc_*.csv")):
        group=csv_rows(file)
        if not group or any(int(r["cases"])!=len(expected) or int(r["metastases_total"])!=known for r in group):
            continue
        arm=file.stem.removeprefix("validation_froc_")
        for b in (.5,1.,2.,3.,4.):
            selected=max((r for r in group if float(r["unmatched_per_case"])<=b+1.e-8),
                         key=lambda q:(int(q["metastases_found"]),-float(q["unmatched_per_case"])))
            out.append(dict(arm=arm,unmatched_budget=b,actual_unmatched=float(selected["unmatched_per_case"]),
                            metastases_found=int(selected["metastases_found"]),metastases_total=known,
                            threshold=float(selected["threshold"]),validation_envelope_only=True))
    write_rows(OUT/"results/验证集相同报警预算.csv",out)


if __name__=="__main__":
    print("complete imaging pairs",endpoints(),flush=True)
    operating()

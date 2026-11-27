"""Check differential effects of clipping/taper, integer levels, and raster processing."""
from pathlib import Path
import nibabel as nib
import numpy as np

from common import BASE,GPT,SLABS,RUNS,RES,read,table,save


def gray(plane):
    return np.rint(np.clip((plane+20.)/180.,0.,1.)*255.)


def err(a,b,roi):
    d=np.abs((a-b)[roi])
    return float(d.mean()),float(d.max()),float(np.mean(d>0))


def main():
    refs={r["lesion"]:r for r in table(BASE/"blind-astra-v1/results/reference.csv")}
    out=[]
    for alias,anchor in read(GPT/"admin/anchors.json").items():
        pid,target=anchor["case"],anchor["target"]
        trial=RUNS/alias
        meta=read(trial/"inputs/manifest.json")
        source=nib.load(meta["source_nifti"])
        rd=nib.load(SLABS/"runs"/target/"reconstruction/routine_four/ct"/f"{pid}.nii")
        ref=refs[target]
        x,y,sx,sy,R=(float(ref[k]) for k in ("x","y","sx","sy","radius"))
        i,j=np.ogrid[:512,:512]
        local=((i-x)**2+(j-y)**2<=R**2)
        for arm,ref_vol in (("low_raster",source),("routine_raster",rd)):
            q=read(trial/"reconstruction"/arm/"qc.json")
            vol=nib.load(Path(q["volume"]))
            for p,s in zip(meta["panels"],q["panels"],strict=True):
                z,inst=p["z_index"],p["dicom_instance"]
                ld=np.asarray(source.dataobj[:,:,z],dtype=np.float32)
                ref_img=np.asarray(ref_vol.dataobj[:,:,z],dtype=np.float32)
                validated=np.asarray(vol.dataobj[:,:,z],dtype=np.float32)
                taper=np.clip(np.minimum(ld+20.,160.-ld)/5.,0.,1.)
                noint=ld+taper*(np.clip(ref_img,-20,160)-np.clip(ld,-20,160))
                quant=ld+taper*(gray(ref_img)-gray(ld))*(180/255)
                roi=np.ones(ld.shape,bool)
                row=dict(alias=alias,target=target,case=pid,arm=arm,instance=inst,
                         key=int(inst==int(ref["instance"])),px_shift_x=s["moving_sample_dx_px"],px_shift_y=s["moving_sample_dy_px"])
                for k,region in (("whole",roi),("ref_disk",local)):
                    for stage,v,base in (("total",validated,ref_img),("raster_after_quant",validated,quant),
                                         ("quant",quant,noint),("window_taper",noint,ref_img)):
                        mean,high,nonzero=err(v,base,region)
                        row.update({f"{stage}_{k}_mae":mean,f"{stage}_{k}_max":high,
                                    f"{stage}_{k}_nonzero_fraction":nonzero})
                out.append(row)
    save(RES/"接口逐层像素误差.csv",out)
    assert len(out)==32
    for row in out:
        if row["key"]:
            print(row["target"],row["arm"],"target disk MAE",round(row["total_ref_disk_mae"],3),
                  "resize + reg",round(row["raster_after_quant_ref_disk_mae"],3),
                  "quant",round(row["quant_ref_disk_mae"],3),"window+taper",round(row["window_taper_ref_disk_mae"],3))


if __name__=="__main__":
    main()

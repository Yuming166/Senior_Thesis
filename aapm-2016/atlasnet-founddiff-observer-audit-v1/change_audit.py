"""Measure what the existing held-out adapters actually changed."""
from pathlib import Path
import numpy as np
from scipy import ndimage
import nibabel as nib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from study import BASE,ROOT,SFT,CT,LIVER,VESSEL,read,save,table,digest

ARMS=("legacy","fidelity","detection_sft")
CASES=("L096","L192")
ROWS=("Lesion ROI","Vessel proxy","Other liver")


def process():
    refs=table(BASE/"blind-astra-v1/results/reference.csv")
    records,images=[],[]
    # Routine-only detected in the previous fixed-threshold archived comparison.
    prev=table(SFT/"results/逐灶对照.csv")
    cited={(r["case"],r["lesion"]) for r in prev if r["arm"]=="routine" and r["hit"]=="1"}-{
            (r["case"],r["lesion"]) for r in prev if r["arm"]=="founddiff" and r["hit"]=="1"}
    for case in CASES:
        base_path=SFT/"runs"/case/"ct"/"founddiff"/(case+".nii")
        ref=nib.load(base_path)
        assert digest(base_path)==read(base_path.with_suffix(".json"))["sha256"]
        data=ref.get_fdata(dtype=np.float32)
        geometry=read(CT/(case+".json"))
        liver_img=nib.load(LIVER/(case+".nii.gz"))
        vessel_img=nib.load(VESSEL/(case+".nii.gz"))
        tissue=np.asanyarray(liver_img.dataobj)>0
        vessels=np.asanyarray(vessel_img.dataobj)==1
        assert all(img.shape==ref.shape and np.allclose(img.affine,ref.affine,atol=1e-4) for img in (liver_img,vessel_img))
        annotated=np.zeros(ref.shape,bool)
        close=np.zeros(ref.shape,bool)
        own=[r for r in refs if r["case"]==case]
        for r in own:
            px,py,rad=[float(r[k]) for k in ("x","y","radius")]
            native=np.asarray(geometry["z_mm"])
            y,x=np.ogrid[:ref.shape[1],:ref.shape[0]]
            d=np.hypot(x-px,y-py).T
            zz=np.abs(native-float(r["z_mm"]))
            annotated |= (d[:,:,None]<=rad)&(zz[None,None,:]<=4)
            close |= (d[:,:,None]<=rad+12)&(zz[None,None,:]<=8)
        vessel_mask=tissue&vessels&~close
        clean=tissue&~close&~ndimage.binary_dilation(vessels,iterations=3)
        regions=dict(lesion_roi=annotated&tissue,vessel_proxy=vessel_mask,other_liver=clean)
        extent=read(CT/(case+".json"))["z_mm"]
        cases_images={}
        for arm in ARMS:
            path=SFT/"runs"/case/"ct"/arm/(case+".nii")
            assert digest(path)==read(path.with_suffix(".json"))["sha256"]
            image=nib.load(path)
            assert ref.shape==image.shape and np.array_equal(ref.affine,image.affine)
            delta=image.get_fdata(dtype=np.float32)-data
            assert np.isfinite(delta).all()
            for region,mask in regions.items():
                selected=delta[mask]
                assert len(selected)
                v=np.abs(selected)
                records.append(dict(case=case,arm=arm,region=region,voxels=len(v),
                    signed_mean=float(selected.mean()),mae=float(v.mean()),p50=float(np.quantile(v,0.50)),
                    p95=float(np.quantile(v,0.95)),p99=float(np.quantile(v,0.99)),max=float(v.max())))
            for r in own:
                key=(case,r["lesion"])
                if key not in cited:
                    continue
                z=int(np.argmin(np.abs(np.asarray(extent)-float(r["z_mm"]))))
                x,y=round(float(r["x"])),round(float(r["y"]))
                box=(slice(x-46,x+47),slice(y-46,y+47),z)
                cases_images.setdefault(key,{"image":data[box].T,"r":float(r["radius"])})[arm]=delta[box].T.copy()
        images.extend(cases_images.items())
    save(ROOT/"results/实际HU改变量.csv",records)
    n=len(images)
    fig,axes=plt.subplots(n,4,figsize=(12,3.055*n),squeeze=False,layout="constrained")
    vmax=max(1.0,float(np.quantile(np.concatenate([np.abs(x[a]).ravel() for _,x in images for a in ARMS]),0.995)))
    labels=("FoundDiff (HU)","Prior adapter – FoundDiff","Fidelity – FoundDiff","Detection-aware – FoundDiff")
    for i,(case,rec) in enumerate(images):
        for j,ax in enumerate(axes[i]):
            arr=rec["image"] if j==0 else rec[ARMS[j-1]]
            if j==0:
                ax.imshow(arr,cmap="gray",vmin=-20,vmax=240)
            else:
                color=ax.imshow(arr,cmap="RdBu_r",vmin=-vmax,vmax=vmax)
            xc=(arr.shape[1]-1)/2
            yc=(arr.shape[0]-1)/2
            ax.add_patch(plt.Circle((xc,yc),rec["r"],fill=False,linewidth=.8,edgecolor="#56d9b3"))
            ax.set_xticks([]);ax.set_yticks([])
            if i==0:ax.set_title(labels[j],fontsize=9)
            if j==0:ax.set_ylabel(case[1],fontsize=10)
    fig.colorbar(color,ax=axes[:,1:],label="Signed change (HU)",shrink=.85,extend="both")
    fig.savefig(ROOT/"results/配对留出病例校正差异.png",dpi=180)
    plt.close(fig)
    print("Verified changes for",len(records),"regions and",n,"matched lesions",flush=True)


if __name__=="__main__":
    process()

"""Separate spatial scales of paired CT differences and quantify fine fluctuations."""
from pathlib import Path
import numpy as np
import nibabel as nib
from scipy.fft import dctn
from scipy.ndimage import distance_transform_edt, gaussian_filter

from measure import BASE, DIAG, EXP, FD, load, mad, read, save, sha

CUTOFFS=(.10,.20,.30)
RADII=(16.,24.)


def setup_rois(geom,spacing,center,radius):
    liv_dist=distance_transform_edt(geom,sampling=spacing)
    a,b=np.ogrid[:geom.shape[0],:geom.shape[1]]
    rr=np.hypot((a-center[0])*spacing[0],(b-center[1])*spacing[1])
    reach=np.clip(1-rr/radius,0,1)
    rad_weight=np.where(rr<radius,0.5-0.5*np.cos(np.pi*reach),0)
    boundary=np.sin(np.pi/2*np.clip(liv_dist/3.,0,1))**2
    return rr,rad_weight*boundary,liv_dist


def measure_residual(ref,img,weight,spacing):
    energy=float(weight.ravel()@weight.ravel())
    assert energy>0
    region=np.where(weight>0)
    window=tuple(slice(a.min(),a.max()+1) for a in region)
    resid=(img[window]-ref[window])*weight[window]
    coeff=dctn(resid,norm="ortho")
    assert np.isclose(np.square(coeff).sum(),np.square(resid).sum(),rtol=1e-8)
    f=np.hypot(np.arange(resid.shape[0])[:,None]/(2*resid.shape[0]*spacing[0]),
               np.arange(resid.shape[1])[None,:]/(2*resid.shape[1]*spacing[1]))
    energy_total=np.square(coeff).sum()
    dc=float(coeff[0,0]**2/energy_total)
    ans=[]
    for cutoff in CUTOFFS:
        lo=float(np.square(coeff[f<=cutoff]).sum())
        hi=energy_total-lo
        ans.append(dict(cutoff_cyc_per_mm=cutoff,error_rms=float(np.sqrt(energy_total/energy)),
             low_freq_rms=float(np.sqrt(lo/energy)),high_freq_rms=float(np.sqrt(hi/energy)),
             low_freq_error_fraction=lo/energy_total,high_freq_error_fraction=hi/energy_total,
             dc_error_fraction=dc))
    return ans


def main():
    anchors=load(EXP/"admin/anchors.json")
    checks=load(EXP/"results/complete.json")
    assert all(sha(EXP/"results"/n)==h for n,h in checks["hashes"].items())
    refs={r["lesion"]:r for r in read(BASE/"blind-astra-v1/results/reference.csv")}
    detector={(r["alias"],r["variant"]):r for r in read(EXP/"results/逐次生成和检测.csv")}
    overview=read(DIAG/"四灶逐层局部对比度.csv")
    prior={(r["alias"],int(r["instance"]),r["arm"]):r for r in overview if r["method"]=="liver_fixed_mm"}
    bands, amplitudes=[],[]
    for alias in sorted(anchors):
        target,pid=(anchors[alias][k] for k in ("target","case"))
        ref=refs[target]
        trial=EXP/"runs"/alias
        m=load(trial/"inputs/manifest.json")
        source=nib.load(m["source_nifti"])
        routine=nib.load(FD/"runs"/target/"reconstruction/routine_four/ct"/f"{pid}.nii")
        liver=nib.load(BASE/"feedback-study-v2/whole/organ"/f"{pid}.nii.gz")
        assert all(q.shape==source.shape and np.allclose(q.affine,source.affine,rtol=0,atol=1e-4)
                   for q in [routine,liver])
        versions={"raw":source}
        for var in ("direct1","direct2","guided1","guided2"):
            assert detector[alias,var]["status"]=="qc_pass"
            qc=load(trial/"reconstruction"/var/"qc.json")
            versions[var]=nib.load(qc["volume"])
            assert sha(Path(qc["volume"]))==qc["volume_sha256"]
        xy=(float(ref["x"]),float(ref["y"]))
        dxdy=(float(ref["sx"]),float(ref["sy"]))
        for p in m["panels"]:
            z,inst=(p[k] for k in ("z_index","dicom_instance"))
            fd=np.asarray(routine.dataobj[:,:,z],dtype=np.float64)
            mask=np.asarray(liver.dataobj[:,:,z])>0
            roi={radius:setup_rois(mask,dxdy,xy,radius) for radius in RADII}
            rr,_,dist=roi[24.]
            surround=(rr>=14)&(rr<=19)&(dist>=2)
            assert int(surround.sum())>=80
            gradient=np.hypot(*np.gradient(gaussian_filter(fd,2),*dxdy))
            flat=surround&(gradient<=np.median(gradient[surround]))
            assert int(flat.sum())>=40
            highpass_fd=mad((fd-gaussian_filter(fd,1.5))[flat])
            assert highpass_fd>0
            for arm,vol in versions.items():
                img=np.asarray(vol.dataobj[:,:,z],dtype=np.float64)
                for radius,(_,weight,_) in roi.items():
                    stat=measure_residual(fd,img,weight,dxdy)
                    bands.extend(dict(target=target,alias=alias,instance=inst,arm=arm,radius_mm=radius,**r) for r in stat)
                hp=mad((img-gaussian_filter(img,1.5))[flat])
                original=prior[alias,inst,arm]
                matched=prior[alias,inst,"routine_slab"]
                amplitudes.append(dict(target=target,alias=alias,instance=inst,arm=arm,flat_pixels=int(flat.sum()),
                    flat_fine_mad=hp,routine_flat_fine_mad=highpass_fd,flat_fine_ratio_to_fd=hp/highpass_fd,
                    all_ring_fine_ratio_to_fd=float(original["rim_highpass_mad"])/float(matched["rim_highpass_mad"]),
                    local_gap_difference=float(original["signed_gap"])-float(matched["signed_gap"])))
    assert len(bands)==480 and len(amplitudes)==80
    save(DIAG/"成对残差频带分解.csv",bands)
    save(DIAG/"局部细尺度波动.csv",amplitudes)
    answers=[]
    for t in sorted({r["target"] for r in bands}):
        for group in ("raw","generated"):
            sb=[r for r in bands if r["target"]==t and r["radius_mm"]==16. and r["cutoff_cyc_per_mm"]==.20
                and (r["arm"]=="raw")== (group=="raw")]
            sa=[r for r in amplitudes if r["target"]==t and (r["arm"]=="raw")== (group=="raw")]
            print(t,group,'low fraction',round(np.median([r["low_freq_error_fraction"] for r in sb]),3),
                'overall rms',round(np.median([r["error_rms"] for r in sb]),3),'fine ratio',
                round(np.median([r["flat_fine_ratio_to_fd"] for r in sa]),3),'all-ring ratio',
                round(np.median([r["all_ring_fine_ratio_to_fd"] for r in sa]),3))
            answers.append(dict(target=t,group=group,n=len(sb),
                 median_rms=np.median([r["error_rms"] for r in sb]),
                 low_freq_error_share_median=np.median([r["low_freq_error_fraction"] for r in sb]),
                 low_freq_rms_median=np.median([r["low_freq_rms"] for r in sb]),
                 high_freq_rms_median=np.median([r["high_freq_rms"] for r in sb]),
                 flat_fine_ratio_median=np.median([r["flat_fine_ratio_to_fd"] for r in sa]),
                 all_ring_fine_ratio_median=np.median([r["all_ring_fine_ratio_to_fd"] for r in sa])))
    save(DIAG/"灰度与细尺度变化汇总.csv",answers)
    for radius in RADII:
        for f in CUTOFFS:
            q=[r for r in bands if r["radius_mm"]==radius and r["cutoff_cyc_per_mm"]==f and r["arm"]!="raw"]
            print("sensitivity",radius,f,len(q),"median low frequency",round(np.median([r["low_freq_error_fraction"] for r in q]),3))
    ga=[r for r in amplitudes if r["arm"]!="raw"]
    print("Fine amplitude < routine",sum(r["flat_fine_ratio_to_fd"]<1 for r in ga),"of",len(ga),
          "median",round(np.median([r["flat_fine_ratio_to_fd"] for r in ga]),3))


if __name__=="__main__":
    main()

"""Fit a patient-cross-validated HU benefit rule using only raw low-dose patch features."""
import argparse
import nibabel as nib
import numpy as np
from scipy.ndimage import gaussian_filter

from selective_folds import EXP, FOLDS, load_low, protocol
from shared_common import OUT, cohorts, read, save, sha, write_rows
from shared_joint import write_ct


FEATURES=("center_median","center_iqr","center_q10","center_q90","noise_mae","noise_q90",
          "neighbor_noise_mae","anatomy_iqr","inplane_x","inplane_y","axial_mae","axial_q90",
          "axial_second_diff","center_neighbor_bias","surround_bias","slice_spacing")
GRID=(-.35,-.20,-.10,-.05,0.,.025,.05,.075,.10,.15,.20,.30,.45,.65,.90,1.30)
AREA_GRID=(.02,.05,.10,.20,.35)
RIDGE=.06
TIE_HU=.002


def slices(bounds):
    return tuple(slice(int(a),int(b)) for a,b in bounds)


def regional_grid(raw, liver, image, target=None):
    sx,sy,sz=map(float,image.header.get_zooms()[:3])
    wx,wy=(max(8,round(16/s)) for s in (sx,sy))
    nonzero=np.where(liver)
    limits=[(int(x.min()),int(x.max())+1) for x in nonzero]
    limits=[(max(0,(a//stride)*stride),min(n,((b+stride-1)//stride)*stride))
            for (a,b),stride,n in zip(limits,(wx,wy,3),liver.shape)]
    features=[]
    boxes=[]
    nvox=[]
    gains=[]
    for z0 in range(*limits[2],3):
        z1=min(z0+3,raw.shape[2])
        zc=min(z0+1,z1-1)
        context_z=np.clip(np.arange(zc-2,zc+3),0,raw.shape[-1]-1)
        for x0 in range(*limits[0],wx):
            x1=min(x0+wx,raw.shape[0])
            for y0 in range(*limits[1],wy):
                y1=min(y0+wy,raw.shape[1])
                b=((x0,x1),(y0,y1),(z0,z1))
                box=slices(b)
                domain=liver[box]
                count=int(domain.sum())
                if count<max(16,round(.10*domain.size)):
                    continue
                px,py=max(0,x0-wx//2),max(0,y0-wy//2)
                patch=np.clip(raw[px:min(x1+wx//2,raw.shape[0]),
                                  py:min(y1+wy//2,raw.shape[1])][:,:,context_z],-150,280)
                smoothed=gaussian_filter(patch,sigma=(max(.6,1.1/sx),max(.6,1.1/sy),0))
                within=(slice(x0-px,x1-px),slice(y0-py,y1-py))
                local=patch[within]
                structure=smoothed[within]
                ref=local[:,:,2]
                q10,q25,med,q75,q90=np.quantile(ref,[.1,.25,.5,.75,.9])
                high=np.abs(local-structure)
                dz=np.diff(structure,axis=2)
                lowq,highq=np.quantile(structure,[.25,.75])
                features.append([med,q75-q25,q10,q90,high[:,:,2].mean(),np.quantile(high[:,:,2],.9),
                     high[:,:,[0,1,3,4]].mean(),highq-lowq,
                     np.abs(np.diff(structure,axis=0)).mean()/sx,np.abs(np.diff(structure,axis=1)).mean()/sy,
                     np.abs(dz).mean()/sz,np.quantile(np.abs(dz),.9)/sz,
                     np.abs(np.diff(dz,axis=2)).mean()/sz,
                     np.median(structure[:,:,2]-.5*(structure[:,:,1]+structure[:,:,3])),
                     med-np.median(patch[:,:,2]),sz])
                boxes.append(b)
                nvox.append(count)
                if target is not None:
                    gains.append(float(np.mean(target[box][domain])))
    x=np.asarray(features,dtype=np.float64)
    boxes=np.array(boxes,dtype=np.int32)
    assert x.shape==(len(boxes),len(FEATURES)) and len(x)>0 and np.isfinite(x).all()
    return dict(x=x,boxes=boxes,limits=np.array(limits,dtype=np.int32),n=np.array(nvox),
                gain=np.array(gains,dtype=np.float64))


def fold_features(case):
    assert case in {c for f in FOLDS for c in f}
    output=EXP/"features"/(case+".npz")
    receipt=output.with_suffix(".json")
    pred=EXP/"oof"/(case+".nii")
    proof=read(pred.with_suffix(".json"))
    assert case in proof["excluded"] and case not in proof["trained_on"]
    assert proof["sha256"]==sha(pred)
    if receipt.is_file():
        assert read(receipt)==dict(sha256=sha(output),oof=proof["sha256"])
        return
    raw,fd,liver,im,nd=load_low(case,"train",use_reference=True)
    phased=nib.load(pred)
    assert phased.shape==im.shape and np.array_equal(phased.affine,im.affine)
    edited=phased.get_fdata(dtype=np.float32)
    gain=np.abs(fd-nd)-np.abs(edited-nd)
    data=regional_grid(raw,liver,im,target=gain)
    temp=output.with_suffix(".part")
    with temp.open("wb") as f:
        np.savez_compressed(f,**data)
    temp.replace(output)
    save(receipt,dict(sha256=sha(output),oof=proof["sha256"]))
    print(case,len(data["x"]),"regional labels",flush=True)


def fit(data,cases):
    xx=np.concatenate([data[c]["x"] for c in cases])
    yy=np.concatenate([data[c]["gain"] for c in cases])
    weights=np.concatenate([data[c]["n"]/data[c]["n"].sum() for c in cases])/len(cases)
    mu=weights@xx
    sigma=np.sqrt(weights@((xx-mu)**2)).clip(min=1.e-6)
    center=float(weights@yy)
    a=(xx-mu)/sigma
    cov=a.T@(a*weights[:,None])
    coef=np.linalg.solve(cov+np.eye(len(FEATURES))*RIDGE,a.T@((yy-center)*weights))
    return dict(mean=mu.tolist(),sd=sigma.tolist(),coef=coef.tolist(),bias=center)


def score(model,x):
    return ((x-model["mean"])/model["sd"])@model["coef"]+model["bias"]


def select(values,mode,cut):
    if mode=="absolute":
        return values>=cut
    order=np.argsort(-values,kind="stable")
    chosen=np.zeros(len(values),dtype=bool)
    chosen[order[:max(1,int(np.ceil(len(values)*cut)))]]=True
    return chosen


def gate(boxes,limits,enabled):
    bounds=slices(limits)
    cropped=np.zeros(tuple(s.stop-s.start for s in bounds),dtype=np.float32)
    offset=limits[:,0][:,None]
    for region in boxes[enabled]-offset:
        cropped[slices(region)]=1.
    edges=gaussian_filter(cropped,sigma=(1.5,1.5,.55),mode="constant")
    # Feather only inside selected cells. At every unselected voxel the edit is exactly zero.
    alpha=np.clip((edges-.50)*2.,0,1)*cropped
    alpha[alpha<1.e-4]=0
    alpha[alpha>1.-1.e-4]=1
    return bounds,alpha


def calibrate():
    _,plan=protocol()
    data={}
    for group in FOLDS:
        for c in group:
            f=EXP/"features"/(c+".npz")
            assert sha(f)==read(f.with_suffix(".json"))["sha256"]
            with np.load(f,allow_pickle=False) as q:
                data[c]={k:q[k] for k in q.files}
    predictions={}
    for fold,cases in enumerate(FOLDS):
        others=sorted(set(data)-set(cases))
        head=fit(data,others)
        for c in cases:
            predictions[c]=score(head,data[c]["x"])
        save(EXP/"admin"/f"gate_fold{fold}.json",dict(trained_on=others,held_out=list(cases),head=head))
    policies=[("absolute",t) for t in GRID]+[("rank_fraction",q) for q in AREA_GRID]
    diagnostics=[]
    for c in sorted(data):
        _,fd,liver,im,nd=load_low(c,"train",use_reference=True)
        pred=EXP/"oof"/(c+".nii")
        assert sha(pred)==read(pred.with_suffix(".json"))["sha256"]
        all_corrected=nib.load(pred).get_fdata(dtype=np.float32)
        baseline=np.abs(fd[liver]-nd[liver])
        diff=np.abs(all_corrected[liver]-nd[liver])
        counter=int(liver.sum())
        fc=data[c]
        bounds=slices(fc["limits"])
        b=fd[bounds]
        correction=all_corrected[bounds]-b
        target=nd[bounds]
        m=liver[bounds]
        old=np.abs(b-target)
        for mode,cut in policies:
            _,alpha=gate(fc["boxes"],fc["limits"],select(predictions[c],mode,cut))
            err=np.abs(b+alpha*correction-target)
            improvement=float((old[m]-err[m]).sum(dtype=np.float64)/counter)
            diagnostics.append(dict(case=c,policy=mode,cutoff=cut,mae_gain_hu=improvement,
                    full_gain_hu=float((baseline-diff).mean()),corrected_fraction=float(np.count_nonzero(alpha[m])/counter)))
        print("calibrated",c,flush=True)
    records=[]
    for mode,cut in policies:
        q=[r for r in diagnostics if (r["policy"],r["cutoff"])==(mode,cut)]
        records.append(dict(policy=mode,cutoff=cut,mean_gain_hu=float(np.mean([r["mae_gain_hu"] for r in q])),
            worst_patient_gain_hu=min(r["mae_gain_hu"] for r in q),
            mean_corrected_fraction=float(np.mean([r["corrected_fraction"] for r in q]))))
    best=max(0.,max(r["mean_gain_hu"] for r in records))
    backed=best>TIE_HU
    if backed:
        feasible=[r for r in records if best-r["mean_gain_hu"]<=TIE_HU]
        selected=min(feasible,key=lambda r:(r["mean_corrected_fraction"],-r["mean_gain_hu"]))
    else:
        # A small, nonempty exploratory action allows the experiment to test selective edits.
        # The no-edit FoundDiff arm remains the zero-benefit calibration reference.
        cautious=[r for r in records if r["policy"]=="rank_fraction" and r["cutoff"]<=.10]
        selected=max(cautious,key=lambda r:(r["mean_gain_hu"],-r["mean_corrected_fraction"]))
    write_rows(EXP/"results/训练折逐例选择校准.csv",diagnostics)
    write_rows(EXP/"results/训练折阈值曲线.csv",records)
    cfg=dict(head=fit(data,sorted(data)),features=FEATURES,training=sorted(data),
        ridge=RIDGE,calibration="cross-prediction for gate head; independent held-out patients for correctors",
        exploratory_only=not backed,calibration_record=selected,
        crossover_full_mean_gain_hu=float(np.mean([r["full_gain_hu"] for r in diagnostics
                                                    if (r["policy"],r["cutoff"])==policies[0]])),
        weights_sha256=plan["full_model_sha256"],data_sha256={c:sha(EXP/"features"/(c+".npz")) for c in data})
    save(EXP/"admin/locked_gate.json",cfg)
    print("locked",selected,flush=True)


def apply_case(case):
    _,plan=protocol()
    assert case in cohorts()["validation"]
    gate_file=EXP/"admin/locked_gate.json"
    rule=read(gate_file)
    assert case not in rule["training"] and rule["weights_sha256"]==plan["full_model_sha256"]
    stamp=OUT/"inputs/selective"/(case+".json")
    if stamp.is_file():
        meta=read(stamp)
        assert meta["gate_sha256"]==sha(gate_file) and sha(stamp.with_suffix(".nii"))==meta["sha256"]
        return
    raw,fd,liver,im=load_low(case,"validation")
    exemplar=OUT/"inputs/multi_A_time"/(case+".nii")
    meta=read(exemplar.with_suffix(".json"))
    assert meta["weight_sha256"]==rule["weights_sha256"] and sha(exemplar)==meta["sha256"]
    assert meta["blind_low_dose_only"] and not meta["annotation_used_for_application"]
    full=nib.load(exemplar)
    assert full.shape==im.shape and np.array_equal(full.affine,im.affine)
    data=regional_grid(raw,liver,im)
    values=score(rule["head"],data["x"])
    policy=rule["calibration_record"]
    chosen=select(values,policy["policy"],policy["cutoff"])
    bounds,alpha=gate(data["boxes"],data["limits"],chosen)
    baseline=fd[bounds]
    correction=np.asarray(full.dataobj[bounds],dtype=np.float32)
    result=fd.copy()
    output=baseline+alpha*(correction-baseline)
    output[alpha==1]=correction[alpha==1]
    assert np.array_equal(baseline[alpha==0],output[alpha==0])
    result[bounds]=output
    hdr=im.header.copy()
    hdr.set_data_dtype(np.float32)
    mask=np.zeros(fd.shape,dtype=np.float32)
    mask[bounds]=alpha
    dst=EXP/"masks"/(case+".nii.gz")
    temp=EXP/"masks"/(case+".part.nii.gz")
    nib.save(nib.Nifti1Image(mask,im.affine,hdr),temp)
    temp.replace(dst)
    covered=float(np.count_nonzero(alpha[liver[bounds]])/liver.sum())
    weight=float(alpha[liver[bounds]].sum(dtype=np.float64)/liver.sum())
    write_ct("selective",case,result,im,dict(blind=True,gate_input="raw_low_dose_five_native_planes",
        gate_sha256=sha(gate_file),full_model_sha256=rule["weights_sha256"],full_input_sha256=meta["sha256"],
        alpha_sha256=sha(dst),policy=policy["policy"],cutoff=policy["cutoff"],
        tiles=int(len(chosen)),selected_tiles=int(chosen.sum()),
        selected_liver_fraction=covered,mean_liver_weight=weight,outside_gate_identical=True,
        routine_or_label_used_for_application=False))
    print(case,int(chosen.sum()),len(chosen),covered,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("mode",choices=("features","calibrate","apply"))
    p.add_argument("cases",nargs="*")
    a=p.parse_args()
    if a.mode=="calibrate":
        calibrate()
    else:
        for c in a.cases:
            (fold_features if a.mode=="features" else apply_case)(c)

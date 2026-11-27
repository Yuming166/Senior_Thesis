"""Audit preprocessing, native raw output and input gradients on an old training case."""
import csv
import json
import sys
import time

import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F

from official_roi import BASE, ORIGINAL, ROOT, predictor, preprocess
from aligned import AlignedObserver, pooled

# Reuse the stamped native HU replacement and the exact physical support from the previous probe.
sys.path.insert(0,str(ORIGINAL))
import fit_probe as prior_probe
prior=prior_probe.prior


def item_for(key):
    banks,_=prior_probe.load_stamped_bank()
    return next(q for group in banks.values() for q in group if q["item_id"]==key)


def locate(item,shape):
    x,y,z=item["xyz"]
    o,s=item["off"],item["side"]
    half=item["fd"].shape[-1]//2
    d=o+12
    target=(slice(x-half+d,x-half+o+s-12),slice(y-half+d,y-half+o+s-12),slice(z-1,z+2))
    support=tuple(slice(c-h,c+h) for c,h in zip((x,y,z),(half,half,prior.Z_HALF)))
    support=support[:2]+(slice(support[2].start,support[2].stop+1),)
    roi=np.zeros(shape,bool)
    roi[support]=np.moveaxis(item["mask"],0,2)
    return target,roi


def load_edit(path,box,device):
    data=np.asarray(nib.load(path).dataobj[box],dtype=np.float32)
    return torch.from_numpy(data.transpose(2,1,0)[:,::-1,::-1].copy()).to(device)


def trace_l310():
    dir=ORIGINAL/"results"
    with open(dir/"训练代理与整卷变化.csv",encoding="utf-8-sig") as f:
        rows=[a for a in csv.DictReader(f) if a["lesion"]=="L310_1" and a["against_founddiff"]=="routine"]
    with open(dir/"训练代理与整卷连续响应.csv",encoding="utf-8-sig") as f:
        data={a["arm"]:a for a in csv.DictReader(f) if a["patch"]=="lesion_region/L310/146/314/186"}
    out=[]
    for r in rows:
        out.append(dict(roi=r["patch"],comparison="complete_routine_vs_founddiff",aggregation="within_each_ROI",
                        delta_small=float(r["delta_proxy"]),delta_whole=float(r["delta_whole"])))
    out.append(dict(roi="L310_1: 5 repeated ROIs",comparison="complete_routine_vs_founddiff",aggregation="median_of_5_paired_deltas",
                    delta_small=np.median([r["delta_small"] for r in out]).item(),
                    delta_whole=np.median([r["delta_whole"] for r in out]).item()))
    for arm in ("routine_core","fit_fidelity","fit_task"):
        out.append(dict(roi="lesion_region/L310/146/314/186",comparison=arm+"_vs_founddiff",aggregation="selected_single_ROI",
                        delta_small=float(data[arm]["proxy_logit"])-float(data["founddiff"]["proxy_logit"]),
                        delta_whole=float(data[arm]["whole_roi_logit"])-float(data["founddiff"]["whole_roi_logit"])))
    f=ROOT/"results"/"L310_1_参考与ROI复核.csv"
    with f.open("w",encoding="utf-8-sig",newline="") as dest:
        w=csv.DictWriter(dest,fieldnames=out[0])
        w.writeheader()
        w.writerows(out)
    return out


def main():
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark=False
    torch.backends.cuda.matmul.allow_tf32=False
    trace_l310()
    case="L143"
    roi_id=json.loads((ORIGINAL/"fit/missed_plan.json").read_text())["patch"]
    files={arm:ORIGINAL/"inputs"/arm/(case+".nii") for arm in ("founddiff","fit_fidelity","routine_core")}
    info=nib.load(files["founddiff"])
    assert nib.aff2axcodes(info.affine)==("L","P","S")
    assert all(nib.load(f).shape==info.shape and np.array_equal(nib.load(f).affine,info.affine) for f in files.values())
    box,roi=locate(item_for(roi_id),info.shape)
    pred=predictor()
    source,props=preprocess(pred,files["founddiff"])
    print("building differentiable native windows",flush=True)
    observer=AlignedObserver(pred,files["founddiff"],props,source.shape[1:],box,roi)
    edits={arm:load_edit(p,box,pred.device) for arm,p in files.items()}
    exact,hybrid_props=preprocess(pred,files["fit_fidelity"])
    assert hybrid_props["bbox_used_for_cropping"]==props["bbox_used_for_cropping"]
    errors=[]
    with torch.no_grad():
        delta,low,high=observer.replacement(edits["fit_fidelity"])
        for tile in observer.tiles:
            raw=observer.soften(delta,low,high,tile.slices,tile.input_matrices).cpu().numpy()
            errors.append(dict(tile=tile.start,max_abs_diff=float(np.max(np.abs(raw-exact[(0,*tile.slices)])))))
    print("preprocessed tiles",errors,flush=True)
    assert max(x["max_abs_diff"] for x in errors)<2e-5
    out=ROOT/"runs"/f"{case}_fit_fidelity_official.npz"
    with np.load(out,allow_pickle=False) as saved:
        truth=observer.official_roi(saved["raw_native_cropped"],saved["bbox"])
    del source,exact
    start=time.monotonic()
    with torch.no_grad():
        got=observer.forward(edits["fit_fidelity"])
        teacher=pooled(observer.forward(edits["routine_core"]))
        baseline=pooled(observer.forward(edits["founddiff"]))
    differences=np.abs(got.cpu().numpy()-truth)
    ref_pool=float(pooled(torch.tensor(truth)))
    parity=dict(case=case,roi=roi_id,processed_tiles=len(observer.tiles),mirrors=len(observer.mirrors),roi_voxels=len(truth),
                tile_input_max_abs=float(max(x["max_abs_diff"] for x in errors)),native_raw_logit_max_abs=float(differences.max()),
                native_raw_logit_mean_abs=float(differences.mean()),native_raw_logit_exact_fraction=float((differences==0).mean()),
                official_pooled=ref_pool,differentiable_pooled=float(pooled(got)),founddiff_pooled=float(baseline),
                scope_matched_reference_pooled=float(teacher),seconds_forward=float(time.monotonic()-start)/3)
    print(parity,flush=True)
    assert differences.max()<0.035 and abs(ref_pool-float(pooled(got)))<0.012
    x=(edits["founddiff"]+0.35*(edits["routine_core"]-edits["founddiff"])).requires_grad_()
    response=pooled(observer.forward(x))
    loss=0.08*F.smooth_l1_loss(F.relu(teacher-response),torch.zeros_like(response),beta=1)
    gradient,=torch.autograd.grad(loss,x)
    assert float(loss.detach())>0 and bool(torch.isfinite(gradient).all()) and float(gradient.norm())>0
    unit=(edits["routine_core"]-edits["founddiff"])
    unit=unit/unit.square().mean().sqrt()
    autodiff=float((gradient*unit).sum())
    rows=[]
    for eps in (0.5,1.0,2.0):
        with torch.no_grad():
            results=[float(0.08*F.smooth_l1_loss(F.relu(teacher-pooled(observer.forward(x+k*eps*unit))),
                            torch.zeros_like(response),beta=1)) for k in (1,-1)]
        numeric=(results[0]-results[1])/(2*eps)
        rows.append(dict(perturbation_rms_hu=eps,numerical=numeric,autodiff=autodiff,
                         relative_error=abs(numeric-autodiff)/max(abs(autodiff),1e-7),
                         same_sign=bool(numeric*autodiff>0)))
        print(rows[-1],flush=True)
    assert any(r["same_sign"] and r["relative_error"]<0.15 for r in rows)
    result={"forward":parity,"gradient":{"active":True,"response":float(response.detach()),"loss":float(loss.detach()),
            "input_grad_l2":float(gradient.norm()),"network_params_require_grad":sum(p.requires_grad for p in observer.network.parameters()),
            "directions":rows},"paired_native_ref":str(files["routine_core"])}
    (ROOT/"results"/"正式窗口前向与梯度核验.json").write_text(json.dumps(result,indent=2,ensure_ascii=False)+"\n")
    print("alignment checks passed",flush=True)


if __name__=="__main__":
    main()

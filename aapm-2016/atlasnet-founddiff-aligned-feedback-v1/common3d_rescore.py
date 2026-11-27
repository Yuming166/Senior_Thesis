"""Fit a lightweight, verified-label-only FoundDiff candidate reranking baseline."""
import nibabel as nib
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit

from common3d_attribution import data, pick
from common3d_data import EXP, setup
from common3d_mayo import NEGATIVE
from multi_eval import frontier, point
from shared_common import locate, read, save, write_rows
from shared_score import freeze, refs, spatial


FIELDS=("component_log_volume","component_axial_span","component_source","central_contrast",
        "neighbor_contrast","contrast_variation")


def feature(p,arr,spacing):
    sx,sy,sz=spacing
    x,y,z=(float(p[k]) for k in ("x","y","z"))
    hx,hy=(int(np.ceil(8/s)) for s in (sx,sy))
    px=slice(max(0,round(x)-hx),min(arr.shape[0],round(x)+hx+1))
    py=slice(max(0,round(y)-hy),min(arr.shape[1],round(y)+hy+1))
    xx,yy=np.ogrid[px.start:px.stop,py.start:py.stop]
    d=np.hypot((xx-x)*sx,(yy-y)*sy)
    voxels=p["component_voxels"] or 0
    volume=voxels*sx*sy*sz
    planes=voxels/max(1,p["max_axial_area_voxels"] or 0)*sz
    picture=arr[px,py][:,:,np.clip(np.arange(round(z)-1,round(z)+2),0,arr.shape[-1]-1)]
    a=np.median(picture[d<=2.5],axis=0)-np.median(picture[(d>=5)&(d<=8)],axis=0)
    return [float(np.log1p(volume)),float(planes),int(p["source"]=="hard_component"),
            float(a[1]),float(np.mean(a)),float(np.std(a))]


def train(plan):
    vec=[]
    annotations=[]
    for case in plan["mayo_train"]:
        image=nib.load(locate(case)/"low.nii")
        arr=image.get_fdata(dtype=np.float32)
        actual,_=refs(case,image)
        known={q["lesion"]:q["diagnosis"].lower() for q in actual if
               q["diagnosis"]=="Cancer (metastasis)" or any(k in q["diagnosis"].lower() for k in NEGATIVE)}
        p=freeze(case,"founddiff","train")
        assert p
        ids=spatial.assignments(p,actual,[case])
        for candidate in p:
            target=ids.get(candidate["candidate"])
            if target in known:
                x=feature(candidate,arr,image.header.get_zooms()[:3])
                y=int(known[target]=="cancer (metastasis)")
                vec.append((x,y))
                annotations.append(dict(case=case,lesion=target,metastasis=y,diagnosis=known[target],
                                       candidate=candidate["candidate"],**dict(zip(FIELDS,x,strict=True))))
    xx=np.array([k for k,_ in vec])
    y=np.array([v for _,v in vec],dtype=float)
    assert set(y)=={0.,1.}
    mu,sd=xx.mean(axis=0),xx.std(axis=0).clip(min=1.e-4)
    f=(xx-mu)/sd
    weights=np.where(y==1,.5/y.sum(),.5/(1-y).sum())
    def objective(v):
        eta=f@v[:-1]+v[-1]
        loss=float(weights@(np.logaddexp(0.,eta)-y*eta)+.18*(v[:-1]@v[:-1]))
        delta=(expit(eta)-y)*weights
        grad=np.r_[f.T@delta+.36*v[:-1],delta.sum()]
        return loss,grad
    best=minimize(objective,np.zeros(f.shape[1]+1),jac=True,method="L-BFGS-B")
    assert best.success
    record=dict(mu=mu.tolist(),sd=sd.tolist(),coef=best.x.tolist(),candidate_inputs=FIELDS,
        training_patients=plan["mayo_train"],true_metastases=int(y.sum()),verified_benign=int((1-y).sum()),
        learning_targets="matched verified diagnoses only",base_log_odds_weight=1.,structural_log_odds_weight=.4)
    save(EXP/"admin/rescore.json",record)
    write_rows(EXP/"results/候选重评分训练来源.csv",annotations)
    return record


def run():
    plan=setup()
    record=train(plan)
    pack,_=data("atlas")
    baseline=pack["founddiff"]
    revised={}
    for case,(p,g) in baseline.items():
        assert case not in record["training_patients"]
        im=nib.load(locate(case)/"low.nii")
        arr=im.get_fdata(dtype=np.float32)
        shape=np.array([feature(c,arr,im.header.get_zooms()[:3]) for c in p])
        f=(shape-record["mu"])/record["sd"]
        coef=np.asarray(record["coef"])
        secondary=f@coef[:-1]+coef[-1]
        original=logit(np.clip([c["score"] for c in p],1.e-7,1-1.e-7))
        revised[case]=([dict(c,score=float(q)) for c,q in zip(p,original+.4*secondary,strict=True)],g)
    rows=[]
    for a,r in (("founddiff",baseline),("rescore",revised)):
        full=list(frontier(r))
        for budget in (4,8):
            better=pick(full,budget)
            hits=point(r,better["threshold"])
            rows.append(dict(arm=a,budget=budget,actual_unmatched=better["unmatched"],metastases=better["metastases"],
                threshold=better["threshold"],hit="|".join(sorted(l for h,_,_ in hits.values() for l in h))))
    write_rows(EXP/"results/固定候选重评分工作点.csv",rows)
    print(record["true_metastases"],record["verified_benign"],rows,flush=True)


if __name__=="__main__":
    run()

"""Build paired native-HU five-slice patches from other patients using frozen FoundDiff."""
from collections import defaultdict
from pathlib import Path
import importlib.util
import sys

import nibabel as nib
import numpy as np
import torch
from scipy.ndimage import binary_erosion, distance_transform_edt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from prepare import BASE, STUDY, digest, dump, read, table

OUT = ROOT / "training"
PATCHES = OUT / "patches"
CT = BASE / "detectors-v1/ct"
REF = BASE / "detectors-full-v1/ct"
MASK = BASE / "feedback-study-v2/whole/organ"
VESSELS = BASE / "detectors-v1/runs/liver_vessels"
TRAIN = ("L067","L109","L143","L192","L286","L310","L333")
VAL = ("L096",)
DEV = ("L291","L506")
BORDER = 12
SEED = 2211


def choose_regions(case, liver, vessel, refs, geom, half, scales):
    rng = np.random.default_rng(SEED + int(case[1:]))
    sx, sy, sz = scales
    positions = np.asarray(geom["z_mm"])
    roi = []
    for ref in refs:
        nz = int(np.argmin(abs(positions - float(ref["z_mm"]))))
        xy = tuple(float(ref[k]) for k in ("x","y"))
        r = float(ref["radius"]) * (sx*sy)**0.5
        roi.append((*xy,nz,r))
    rows = []
    for x,y,z,_ in roi:
        for dx,dy,dz in ((0,0,-1),(0,0,0),(0,0,1),(-3,2,0),(3,-2,0)):
            tx,ty,tz = round(x + dx/sx),round(y + dy/sy),z+dz
            if half <= tx < liver.shape[0]-half and half <= ty < liver.shape[1]-half and 2<=tz<liver.shape[2]-2:
                rows.append(("lesion_region", tx, ty, tz))
    supported = np.flatnonzero(liver.sum(axis=(0,1))>=1000)
    supported = supported[(supported>=2)&(supported<liver.shape[2]-2)]
    depth = np.unique(np.quantile(supported, np.linspace(0.12,0.88,9)).astype(int))
    for z in depth:
        liver_core = binary_erosion(liver[:,:,z], iterations=7)
        liver_core[:half,:] = liver_core[-half:,:] = False
        liver_core[:,:half] = liver_core[:,-half:] = False
        d = distance_transform_edt(~vessel[:,:,z], sampling=(sx,sy))
        src = {"normal_liver": liver_core & (d >= 9), "vessel": liver_core & vessel[:,:,z]}
        for label, mask in src.items():
            points = np.argwhere(mask)
            for x,y,z0,r in roi:
                if abs(z-z0)*sz<=12:
                    limit = r+17
                    points = points[np.hypot((points[:,0]-x)*sx,(points[:,1]-y)*sy)>limit]
            if len(points):
                for i in rng.choice(len(points), size=min(len(points),2), replace=False):
                    rows.append((label,int(points[i,0]),int(points[i,1]),int(z)))
    return rows, roi


def get_restore():
    spec = importlib.util.spec_from_file_location("original_founddiff_inference", STUDY/"restore.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_sources(case):
    files = dict(ld=CT/(case+".nii"), routine=REF/(case+".nii"), liver=MASK/(case+".nii.gz"),
                 vessels=VESSELS/(case+".nii.gz"))
    images = {key:nib.load(path) for key,path in files.items()}
    origin = images["ld"]
    assert all(v.shape==origin.shape and np.allclose(v.affine,origin.affine,rtol=0,atol=1e-4) for v in images.values())
    data = {k:np.asanyarray(v.dataobj) for k,v in images.items()}
    data["liver"] = data["liver"] > 0
    # For TotalSegmentator's liver_vessels task, class 1 is vessel and class 2 is tumor.
    data["vessels"] = data["vessels"] == 1
    return data, files, [float(z) for z in origin.header.get_zooms()]


def make_patient(case, model, restore, receipt, refs):
    output = PATCHES / f"{case}.npz"
    qc = output.with_suffix(".json")
    if output.exists() and qc.exists():
        assert read(qc)["sha256"] == digest(output)
        return
    data, files, scales = load_sources(case)
    geom = read(CT/(case+".json"))
    sx,sy,sz = scales
    # Round 52 mm of context to an even native voxel count. Keep every patient's grid.
    side = 2*round(52 / (sx+sy))
    half = side//2
    samples, lesions = choose_regions(case, data["liver"], data["vessels"], refs, geom, half, scales)
    assert any(row[0] == "vessel" for row in samples), f"No vessel centers for {case}"
    needed = sorted({z+d for _,_,_,z in samples for d in range(-2,3)})
    first = {}
    for z in needed:
        ld = data["ld"][:,:,z].astype(np.float32)
        th = torch.from_numpy(np.ascontiguousarray(np.clip((ld.T+1000)/3000,0,1))[None,None]).cuda()
        seed = restore.SEED + int(case[1:])*10000 + geom["instance"][z]
        torch.cuda.manual_seed(seed)
        output_hu = (model.sample([th],batch_size=1,last=True)[-1][0,0].cpu().numpy().T*3000-1000).copy()
        assert np.isfinite(output_hu).all()
        outside = (ld < -1000) | (ld > 2000)
        output_hu[outside] = ld[outside]
        first[z] = output_hu
    samples_by_key = defaultdict(list)
    for label,x,y,z in samples:
        sl = (slice(x-half,x+half),slice(y-half,y+half))
        span = slice(z-2,z+3)
        supervised = slice(z-1,z+2)
        raw = np.moveaxis(data["ld"][sl+(span,)],-1,0).astype(np.float32)
        f = np.stack([first[i][sl] for i in range(z-2,z+3)])
        target = np.moveaxis(data["routine"][sl+(supervised,)], -1, 0).astype(np.float32)
        liv = np.moveaxis(data["liver"][sl+(supervised,)],-1,0)
        v = np.moveaxis(data["vessels"][sl+(supervised,)],-1,0)
        xx, yy = np.ogrid[x-half:x+half,y-half:y+half]
        lesion = np.zeros_like(liv)
        for tx,ty,tz,r in lesions:
            circle = np.hypot((xx-tx)*sx,(yy-ty)*sy) <= r+2
            for i,k in enumerate(range(z-1,z+2)):
                if abs(k-tz)*sz <= 6:
                    lesion[i] |= circle
        for key, val in dict(raw=raw, f=f, target=target, liver=liv, vessel=v, lesion=lesion,
                             category=label, coordinates=(x,y,z)).items():
            samples_by_key[key].append(val)
    tmp = output.with_name(output.stem+".part.npz")
    np.savez_compressed(tmp, **{k:np.stack(v) for k,v in samples_by_key.items()})
    tmp.replace(output)
    counts = {s:sum(row[0]==s for row in samples) for s in ("lesion_region","normal_liver","vessel")}
    dump(qc, dict(case=case, spacing_mm=scales, native_side=side, input_planes=5, output_planes=3,
                  total_training_patches=len(samples), stratum_counts=counts, frozen_founddiff_slices=len(needed), vessel_label=1,
                  source_sha256={k:digest(p) for k,p in files.items()}, founddiff_sha256=receipt["ema_state_sha256"],
                  sha256=digest(output)))
    print(case, counts, len(needed), "slices", flush=True)


@torch.inference_mode()
def main():
    assert not set(DEV)&set(TRAIN+VAL) and not set(TRAIN)&set(VAL)
    PATCHES.mkdir(exist_ok=True)
    dump(OUT/"split.json", {"train":TRAIN,"validation":VAL,"mechanism_development_cases_withheld":DEV,
                           "seed":SEED,"source_model":"published FoundDiff EMA","atlasnet_used_to_train":False})
    labels = table(BASE/"blind-astra-v1/results/reference.csv")
    restore = get_restore()
    torch.set_num_threads(4)
    model,receipt = restore.build(torch.device("cuda"))
    for case in TRAIN+VAL:
        make_patient(case,model,restore,receipt,[r for r in labels if r["case"]==case])


if __name__=="__main__":
    main()

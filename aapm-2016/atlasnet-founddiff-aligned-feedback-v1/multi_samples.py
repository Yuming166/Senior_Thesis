"""Prepare patient-balanced, paired training patches and a wide-candidate lesion registry."""
import nibabel as nib
import numpy as np
from scipy.ndimage import distance_transform_edt
from skimage.filters import sato

from multi_common import EXP, SEED, protocol
from shared_common import MODEL, OUT, THRESHOLD, cohorts, csv_rows, locate, read, save, sha, write_rows
from shared_score import describe, freeze, refs, source


def support(xyz, sx, sy):
    x, y, z = (int(round(q)) for q in xyz)
    hx, hy = (round(16/s) for s in (sx,sy))
    outer = ((x-hx-12,x+hx+12), (y-hy-12,y+hy+12), (z-2,z+3))
    edit = ((x-hx,x+hx), (y-hy,y+hy), (z-1,z+2))
    return outer, edit


def scope_arm(case, lesion):
    for f in locate(case).glob("scope*.json"):
        if read(f)["target"] == lesion:
            return f.stem
    return "screen-scope-"+lesion


def training_sites():
    rows = csv_rows(OUT/"results/39处训练转移灶分层.csv")
    assert len(rows) == 39
    out = []
    for case in sorted({r["case"] for r in rows}):
        assert case in cohorts()["train"]
        primary = [r for r in rows if r["case"] == case]
        native = locate(case)
        annotation, _ = refs(case,nib.load(native/"routine.nii"))
        clinical = {r["lesion"]:r for r in annotation}
        arm_rows = {}
        for a in ("founddiff","routine"):
            score = freeze(case,a,"train")
            assert score
            arm_rows[a] = {r["lesion"]:r for r in describe(case,a,"train",score)[1]}
        for row in primary:
            target = row["lesion"]
            label = clinical[target]
            f = arm_rows["founddiff"][target]
            h = arm_rows["routine"][target]
            scoped = None
            if row["scope_top50"] in ("0","1"):
                arm = scope_arm(case,target)
                p = freeze(case,arm,"train")
                assert p
                scoped = next(r for r in describe(case,arm,"train",p)[1] if r["lesion"]==target)
            f_score = float(f["best_eligible_score"] or 0)
            f_match = bool(f["hit_top50"])
            restoration = f_score < THRESHOLD and scoped is not None and bool(scoped["hit_top50"])
            if restoration:
                kind = "R"
            elif f_match:
                kind = "K"
            else:
                kind = "other"
            xyz = [float(label[k]) for k in ("native_x","native_y","native_z")]
            out.append(dict(case=case, lesion=target, role=kind, x=xyz[0], y=xyz[1], z=xyz[2],
                radius_pixels=label["radius"], spacing_x=label["sx"], spacing_y=label["sy"],
                founddiff_top5=f["hit_top5"],founddiff_top50=f["hit_top50"],
                founddiff_rank=f["best_eligible_rank"],founddiff_candidate_score=f["best_eligible_score"],
                founddiff_native_peak=f["native_probability_in_annotation"],routine_top50=h["hit_top50"],
                scope_top50=scoped["hit_top50"] if scoped else "",
                scope_rank=scoped["best_eligible_rank"] if scoped else "",
                scope_candidate_score=scoped["best_eligible_score"] if scoped else "",
                training_reason=("matched_same_scope_threshold_crossing" if restoration else
                    "known_baseline_hit" if f["hit_top5"] else
                    "above_threshold_but_not_top5" if f_score>=THRESHOLD else
                    "routine_observer_miss" if not h["hit_top50"] else "local_reference_not_actionable_or_unchecked")))
    write_rows(EXP/"results/39处训练病灶宽候选分层.csv",out)
    return out


def ordinary(case, fd, liver, known, sx, sy, sz, seed):
    rng = np.random.default_rng(seed)
    ids = np.flatnonzero(liver.reshape(-1,liver.shape[2]).sum(axis=0)>400)
    sampled = ids[np.linspace(0,len(ids)-1,min(17,len(ids))).astype(int)]
    by_kind = {a:[] for a in ("parenchyma","edge","vessel_like")}
    for z in sampled:
        if z<2 or z>=fd.shape[2]-2:
            continue
        mask = liver[:,:,z]
        interior = distance_transform_edt(mask,sampling=(sx,sy))
        mask = mask.copy()
        margin=round(17/min(sx,sy))+13
        mask[:margin]=mask[-margin:]=False
        mask[:,:margin]=mask[:,-margin:]=False
        for gt in known:
            if abs(float(gt["native_z"])-z)*sz <= 10:
                x,y=round(gt["x"]),round(gt["y"])
                ext=int(np.ceil(gt["radius"]+17/min(sx,sy)))
                mask[max(0,x-ext):x+ext+1,max(0,y-ext):y+ext+1]=False
        xx,yy = np.nonzero(mask & (interior>6))
        modes = {"parenchyma":mask & (interior>8), "edge":mask & (interior<=4)}
        if len(xx):
            box = (slice(xx.min()-4,xx.max()+5),slice(yy.min()-4,yy.max()+5))
            ridge = sato(fd[box+(z,)], sigmas=(1,2.5), black_ridges=False)
            local = (mask & (interior>6))[box] & (fd[box+(z,)] > np.percentile(fd[xx,yy,z],55))
            if local.any() and float(ridge[local].max()) > 0:
                pick=np.zeros_like(mask)
                pick[box]=local & (ridge>=np.quantile(ridge[local],.97))
                modes["vessel_like"] = pick
        for kind, candidates in modes.items():
            coordinates = np.argwhere(candidates)
            if len(coordinates):
                x,y = coordinates[int(rng.integers(len(coordinates)))]
                by_kind[kind].append((int(x),int(y),int(z)))
    result=[]
    for kind, pts in by_kind.items():
        assert pts, (case,kind)
        order = rng.permutation(len(pts))[:4]
        for i, pos in enumerate(order,1):
            x,y,z=pts[int(pos)]
            result.append(dict(case=case, lesion=f"{case}-{kind}-{i}", role=kind,
                x=x,y=y,z=z,radius_pixels=0.,spacing_x=sx,spacing_y=sy))
    return result


def prepare():
    protocol()
    target = EXP/"admin/sampling_manifest.json"
    if target.is_file():
        return read(target)
    groups = training_sites()
    data_dir = EXP/"admin/patches"
    data_dir.mkdir(exist_ok=True)
    result=[]
    for number, case in enumerate(sorted({r["case"] for r in groups})):
        p = locate(case)
        fd_path, output = source(case,"founddiff","train")
        routine = p/"routine.nii"
        low = p/"low.nii"
        hashes = read(p/"pair_verified.json")["archive_sha256"]
        assert sha(routine)==hashes["routine"] and sha(low)==hashes["low"]
        liver_file=output/"segmentation.nii.gz"
        receipt=read(output/"complete.json")
        assert sha(fd_path)==receipt["source_sha256"]
        assert sha(liver_file)==receipt["outputs_sha256"][liver_file.name]
        images={k:nib.load(f) for k,f in (("raw",low),("fd",fd_path),("ref",routine),("mask",liver_file))}
        orig=images["fd"]
        assert all(im.shape==orig.shape and np.allclose(im.affine,orig.affine) for im in images.values())
        sx,sy,sz=map(float,orig.header.get_zooms()[:3])
        liver=np.isin(np.asanyarray(images["mask"].dataobj),read(MODEL/"dataset.json")["labels"]["liver"])
        ct={k:im.get_fdata(dtype=np.float32) for k,im in images.items() if k!="mask"}
        known,_=refs(case,orig)
        cards=[r for r in groups if r["case"]==case]+ordinary(case,ct["fd"],liver,known,sx,sy,sz,SEED+number)
        for row in cards:
            x,y,z=(row[k] for k in "xyz")
            outer,edit=support((x,y,z),sx,sy)
            assert all(0<=i<j<=n for (i,j),n in zip(outer,orig.shape)),row["lesion"]
            pch=tuple(slice(*edge) for edge in outer)
            kept=np.zeros(liver[pch].shape,dtype=bool)
            xx,yy=np.ogrid[outer[0][0]:outer[0][1],outer[1][0]:outer[1][1]]
            for gt in known:
                distance=np.hypot((xx-gt["x"])*sx,(yy-gt["y"])*sy)
                planes=np.abs(np.arange(*outer[2])-float(gt["native_z"]))*sz <= 8.1
                kept |= (distance<=gt["radius"]*min(sx,sy)+4)[:,:,None] & planes
            dest=data_dir/(row["lesion"]+".npz")
            np.savez(dest, **{k:np.moveaxis(im[pch],-1,0) for k,im in ct.items()},
                liver=np.moveaxis(liver[pch],-1,0),lesion=np.moveaxis(kept,-1,0))
            result.append(dict(**row,context_xyz=outer,edit_xyz=edit,spacing_z=sz,shape=orig.shape,
                path=str(dest),sha256=sha(dest),paired_only=row["role"] not in ("R","K")))
        print(case,len(cards),flush=True)
    save(target,result)
    return result


if __name__ == "__main__":
    prepare()

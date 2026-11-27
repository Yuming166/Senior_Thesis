"""Freeze every A/B candidate set and compare to the existing valid endpoints."""
from pathlib import Path
from collections import defaultdict
import numpy as np
import nibabel as nib
from scipy.optimize import linear_sum_assignment

from prepare import BASE, ROOT, STUDY, GPT, SLABS, THRESHOLD, digest, dump, read, table
from common import save
from score import eval_arm, imp, maximum, old, old_native

RES = ROOT / "results"
measure = imp("prior_fixed_roi_metrics", GPT / "contrast_diagnosis/measure.py")
GEOMETRY = BASE / "detectors-v1/ct"


def freeze():
    locked = read(ROOT / "admin/protocol.json")
    result, hashes = defaultdict(dict), {}
    previous = read(STUDY / "results/complete.json")
    assert previous["threshold"] == THRESHOLD == locked["threshold"]
    assert all(digest(STUDY / "results" / n) == sha for n,sha in previous["files"].items())
    anchors = read(GPT / "admin/anchors.json")
    for key, e in locked["settings"].items():
        case, arm, alias = (e[k] for k in ("case","arm","alias"))
        old.PID = case
        old.STUDY = ROOT / "runs" / alias
        old.HERE = old.STUDY / "detection"
        native = old.HERE / arm / "native" / case
        rows = old.freeze_edited(arm)
        assert len(rows) == 5
        hashes[key] = digest(old.HERE / arm / "frozen.json")
        receipt = read(native / "complete.json")
        assert receipt["infer_runner_sha256"] == receipt["export_runner_sha256"] == digest(ROOT/"atlas_native.py")
        raw_native = old.RAW / "inference" / case
        prior = read(raw_native / "complete.json")
        assert prior["infer_runner_sha256"] == old.LOCK["runner_sha256"] == digest(old.RAW/"inference/run.py")
        settings = ("model_sha256","patch_size","configuration","mirror_axes","gaussian","tile_step_size",
                    "logit_dtype","cuda_autocast","pytorch_cuda","cudnn","versions")
        assert all(receipt[k]==prior[k] for k in settings)
        result[alias][arm] = (rows, native / "liver_lesion_probability.nii.gz", e)
        if "raw" in result[alias]:
            continue
        old.STUDY = STUDY / "runs" / alias
        old.HERE = old.STUDY / "detection"
        orig_fd = old.HERE / "founddiff/frozen.json"
        assert digest(orig_fd) == read(STUDY/"admin/candidates_frozen.json")["founddiff"][alias]
        fd_csv = orig_fd.with_name("primary.csv")
        origin_receipt = old.HERE/"founddiff/native"/case/"complete.json"
        fd_lock = read(orig_fd)
        assert digest(fd_csv) == fd_lock["primary_sha256"]
        assert digest(origin_receipt) == fd_lock["native_receipt_sha256"]
        native_fd = origin_receipt.with_name("liver_lesion_probability.nii.gz")
        assert digest(native_fd)==read(origin_receipt)["outputs_sha256"][native_fd.name]
        raw_map = raw_native / "liver_lesion_probability.nii.gz"
        assert digest(raw_map)==prior["outputs_sha256"][raw_map.name]
        routine_rows, routine_map = old_native(anchors[alias])
        for a,scores,prob in (("raw",old.checked_archive("raw"),raw_map),
                              ("founddiff",table(fd_csv),native_fd),
                              ("routine_slab",routine_rows,routine_map)):
            result[alias][a] = (scores,prob,dict(group="existing",uses_annotation=False,uses_routine=a=="routine_slab"))
    dump(ROOT/"admin/candidates_frozen.json", {"threshold":THRESHOLD,"locks":hashes})
    assert len(hashes)==20
    return result, anchors


def fp_pairs(baseline, current, ref):
    sx,sy = [float(ref[k]) for k in ("sx","sy")]
    dist = np.full((len(baseline),len(current)), np.inf)
    for i,a in enumerate(baseline):
        for j,b in enumerate(current):
            dz = float(a["z_mm"])-float(b["z_mm"])
            d = np.sqrt(((float(a["x"])-float(b["x"]))*sx)**2+
                        ((float(a["y"])-float(b["y"]))*sy)**2+dz**2)
            if abs(dz)<=8 and d<=10:
                dist[i,j] = d
    ii,jj = linear_sum_assignment(np.where(np.isfinite(dist),dist,1e5))
    linked = [(baseline[i],current[j],"retained",float(dist[i,j]))
              for i,j in zip(ii,jj) if np.isfinite(dist[i,j])]
    seen_a = {a["candidate_id"] for a,_,_,_ in linked}
    seen_b = {b["candidate_id"] for _,b,_,_ in linked}
    linked += [(a,{},"ceased",None) for a in baseline if a["candidate_id"] not in seen_a]
    linked += [({},b,"new",None) for b in current if b["candidate_id"] not in seen_b]
    return linked


def audit():
    selections, anchors = freeze()
    labels = table(BASE/"blind-astra-v1/results/reference.csv")
    prior_summary = {(r["alias"],r["arm"]):r for r in table(STUDY/"results/逐灶检测对照.csv")}
    findings, alarms, detail, roi = [], [], [], []
    for alias, arms in selections.items():
        case,target = (anchors[alias][k] for k in ("case","target"))
        refs = [dict(r,alias=case) for r in labels if r["case"]==case]
        ref = next(r for r in refs if r["lesion"]==target)
        geo = read(GEOMETRY/(case+".json"))
        manifest = read(GPT/"runs"/alias/"inputs/manifest.json")
        source_path = Path(manifest["source_nifti"])
        f_path = STUDY/"runs"/alias/"reconstruction/founddiff/ct"/(case+".nii")
        n_path = SLABS/"runs"/target/"reconstruction/routine_four/ct"/(case+".nii")
        mask = nib.load(BASE/"feedback-study-v2/whole/organ"/(case+".nii.gz"))
        source = nib.load(source_path)
        ref_n = nib.load(n_path)
        assert mask.shape==source.shape and np.allclose(mask.affine,source.affine,atol=1e-4)
        y,x,r,sx,sy = [float(ref[k]) for k in ("y","x","radius","sx","sy")]
        xx,yy = np.ogrid[:source.shape[0],:source.shape[1]]
        mm = np.hypot((xx-x)*sx,(yy-y)*sy)
        px = np.hypot(xx-x,yy-y)
        refs_by_plane = []
        for panel in manifest["panels"]:
            z,instance = panel["z_index"],panel["dicom_instance"]
            liv = np.asarray(mask.dataobj[:,:,z])>0
            refs_by_plane.append((z,instance,np.asarray(ref_n.dataobj[:,:,z],dtype=np.float32),
                                  (mm>=14)&(mm<=19)&liv,(px<=1.5*r)&liv))
        _, baseline, _, _ = eval_arm(arms["raw"][0],refs,target)
        baseline_hits = eval_arm(arms["raw"][0],refs,target)[0]
        for arm,(rows,prob,meta) in sorted(arms.items()):
            tag = dict(case=case, alias=alias, target=target, group=meta["group"], arm=arm)
            hits,fp,candidate,matches = eval_arm(rows,refs,target)
            pairs = fp_pairs(baseline, fp, ref)
            for a,b,status,d in pairs:
                keys = ("candidate_id","dicom_instance","x","y","z_mm","score")
                alarms.append(dict(**tag,status=status,distance_mm=d,
                    **{"raw_"+k:a.get(k,"") for k in keys},
                    **{"current_"+k:b.get(k,"") for k in keys}))
            top = maximum(prob,geo,ref)
            if meta["group"]=="existing":
                p = prior_summary[(alias,arm)]
                assert int(target in hits)==int(p["target_hit"]) and abs(top-float(p["local_max"]))<1e-8
                assert int(p["fp"])==len(fp)
            row = dict(**tag, alpha=meta.get("alpha",""), radius_mm=meta.get("radius_mm",""),
                       target_hit=int(target in hits), local_max=top, top5_score=candidate["score"] if candidate else "",
                       found="|".join(sorted(hits-baseline_hits)), lost="|".join(sorted(baseline_hits-hits)),
                       all_matched="|".join(sorted(hits)), raw_fp=len(baseline), unmatched=len(fp),
                       net_unmatched=len(fp)-len(baseline),
                       new_alarms=sum(s=="new" for _,_,s,_ in pairs), ceased_alarms=sum(s=="ceased" for _,_,s,_ in pairs),
                       retained_alarms=sum(s=="retained" for _,_,s,_ in pairs))
            findings.append(row)
            for p in rows:
                detail.append(dict(**tag,**{k:p[k] for k in ("candidate_id","rank","dicom_instance","x","y","slice_z_mm","score")},
                                   called=int(float(p["score"])>=THRESHOLD), lesion=matches.get(p["candidate_id"],"")))
            if arm in ("raw","founddiff","routine_slab"):
                path = {"raw":source_path,"founddiff":f_path,"routine_slab":n_path}[arm]
            else:
                qc = read(ROOT/"runs"/alias/"reconstruction"/arm/"qc.json")
                path = Path(qc["volume"])
                assert digest(path)==qc["volume_sha256"]
            image = nib.load(path)
            for z,instance,routine,ring,shape in refs_by_plane:
                stats = measure.statistics(np.asarray(image.dataobj[:,:,z],dtype=np.float32), routine, mm<=5, ring, shape)
                roi.append(dict(**tag, slice=instance, key_slice=int(instance==int(ref["instance"])), **stats))
    for name, rows in (("逐灶检测.csv",findings),("未匹配报警位置.csv",alarms),
                       ("全部锁定候选.csv",detail),("四层HU和高频波动.csv",roi)):
        save(RES/name,rows)
    assert len(findings)==32 and len(detail)==160 and len(roi)==128
    describe(findings)
    return findings


def describe(rows):
    lines = ["FoundDiff 四层机制对照", "",
             "A 组从原始低剂量与 FoundDiff 做全层固定比例融合，仅改原四层。B 组使用标注给定的 20 或 32 mm 圆柱 ROI，向外 4 mm 余弦过渡。ROI 内外交换仅用于机制分析。",
             "原始低剂量、FoundDiff 以及同范围常规剂量替换为既有端点。所有版本沿用冻结 AtlasNet 整卷候选与 0.57547 阈值。未匹配报警指没有与现有标注匹配的候选。",
             "", "A 组｜找回目标｜丢失低剂量原有检出｜未匹配报警合计｜新增位置"]
    for arm in ("raw","mix25","mix50","mix75","founddiff","routine_slab"):
        z = [r for r in rows if r["arm"]==arm]
        lost = sum(len(r["lost"].split("|")) for r in z if r["lost"])
        lines.append(f"{arm}｜{sum(r['target_hit'] for r in z)}/4｜{lost}｜{sum(r['unmatched'] for r in z)}｜{sum(r['new_alarms'] for r in z)}")
    lines.extend(["","B 组｜病灶｜ROI 内版本｜半径 mm｜命中｜目标附近最高分｜整卷未匹配报警"])
    for item in sorted((r for r in rows if r["group"]=="B"), key=lambda r:(r["target"],r["radius_mm"],r["arm"])):
        lines.append(f"B｜{item['target']}｜{item['arm']}｜{item['radius_mm']}｜{item['target_hit']}｜{item['local_max']:.6f}｜{item['unmatched']}")
    report = RES/"机制对照报告.txt"
    report.write_text("\n".join(lines)+"\n")
    print(*lines,sep="\n",flush=True)


if __name__=="__main__":
    audit()

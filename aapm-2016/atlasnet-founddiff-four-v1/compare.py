"""Match sealed AtlasNet candidates and audit native-grid lesion contrast."""
from collections import defaultdict
from pathlib import Path
import sys

import nibabel as nib
import numpy as np

ROOT = Path(__file__).resolve().parent
BASE = ROOT.parent
PREVIOUS = BASE / "atlasnet-interface-recovery-v1"
sys.path.insert(0, str(PREVIOUS))
from common import GPT, SLABS, THRESHOLD, digest, dump, read, save, table
from score import eval_arm, fp_difference, imp, maximum, old, old_native

RESULTS = ROOT / "results"
DIAGNOSTICS = GPT / "contrast_diagnosis"
measure = imp("previous_roi_measurements", DIAGNOSTICS / "measure.py")
ARMS = ("raw", "founddiff", "direct1", "direct2", "guided1", "guided2", "routine_slab")


def checked_previous():
    lock = read(GPT / "results/complete.json")
    assert all(digest(GPT / "results" / n) == sha for n, sha in lock["hashes"].items())
    assert digest(GPT / "admin/candidates_frozen.json") == lock["candidates_frozen_sha256"]
    assert lock["threshold"] == THRESHOLD
    attempts = table(GPT / "results/逐次生成和检测.csv")
    assert len(attempts) == 16 and all(row["status"] == "qc_pass" for row in attempts)
    return attempts


def freeze_inputs(anchors, attempts):
    volumes = read(ROOT / "admin/volumes_frozen.json")["aliases"]
    wrapper_sha = digest(ROOT / "atlas_native.py")
    locked_runner_sha = old.LOCK["runner_sha256"]
    assert digest(old.RAW / "inference/run.py") == locked_runner_sha
    data, hashes = {}, {}
    for alias, anchor in anchors.items():
        case = anchor["case"]
        old.PID = case
        trial = ROOT / "runs" / alias
        old.STUDY, old.HERE = trial, trial / "detection"
        manifest = read(GPT / "runs" / alias / "inputs/manifest.json")
        source = Path(manifest["source_nifti"])
        qc_file = trial / "reconstruction/founddiff/qc.json"
        assert digest(qc_file) == volumes[alias]
        qc = read(qc_file)
        assert qc["source_sha256"] == digest(source) == manifest["source_sha256"]
        result = old.HERE / "founddiff"
        raw_native = old.RAW / "inference" / case
        primary = old.freeze_edited("founddiff")
        assert len(primary) == 5
        founddiff_native = result / "native" / case
        atlas = read(founddiff_native / "complete.json")
        prior = read(raw_native / "complete.json")
        assert atlas["infer_runner_sha256"] == atlas["export_runner_sha256"] == wrapper_sha
        assert prior["infer_runner_sha256"] == prior["export_runner_sha256"] == locked_runner_sha
        settings = ("model_sha256", "patch_size", "configuration", "mirror_axes", "gaussian",
                    "tile_step_size", "logit_dtype", "cuda_autocast", "pytorch_cuda", "cudnn", "versions")
        assert all(atlas[key] == prior[key] for key in settings)
        hashes[alias] = digest(result / "frozen.json")
        routine, routine_prob = old_native(anchor)
        previous = {row["variant"]: row for row in attempts if row["alias"] == alias}
        control = SLABS / "runs" / anchor["target"] / "reconstruction/routine_four"
        routine_path = control / "ct" / (case + ".nii")
        routine_qc = read(control / "qc.json")
        assert digest(routine_path) == routine_qc["output_sha256"]
        assert routine_qc["replaced_instances"] == qc["dicom_instances"]
        native_qc = read(raw_native / "complete.json")
        raw_prob = raw_native / "liver_lesion_probability.nii.gz"
        assert digest(raw_prob) == native_qc["outputs_sha256"][raw_prob.name]
        data[alias] = {
            "source": source, "manifest": manifest, "routine": routine_path, "previous": previous,
            "detection": {
                "raw": (old.checked_archive("raw"), raw_prob),
                "routine_slab": (routine, routine_prob),
                "founddiff": (primary, founddiff_native / "liver_lesion_probability.nii.gz"),
            },
            "image": {"raw": source, "routine_slab": routine_path, "founddiff": Path(qc["volume"])},
        }
        for name in previous:
            info = read(GPT / "runs" / alias / "reconstruction" / name / "qc.json")
            path = Path(info["volume"])
            assert digest(path) == info["volume_sha256"]
            data[alias]["image"][name] = path
    dump(ROOT / "admin/candidates_frozen.json", {"founddiff": hashes, "threshold": THRESHOLD})
    return data


def summarize_detection(anchors, data, refs):
    detection, comparisons, alarms = [], [], []
    gpt_candidates = table(GPT / "results/全部固定候选.csv")
    for alias, anchor in anchors.items():
        target, case = anchor["target"], anchor["case"]
        items = data[alias]
        case_refs = [dict(row, alias=case) for row in refs if row["case"] == case]
        target_row = next(row for row in case_refs if row["lesion"] == target)
        geom = read(items["source"].with_suffix(".json"))
        raw_rows = items["detection"]["raw"][0]
        raw_hits, raw_fp, _, _ = eval_arm(raw_rows, case_refs, target)
        for arm in ARMS:
            tag = dict(alias=alias, target=target, case=case, arm=arm)
            if arm in items["previous"]:
                row = items["previous"][arm]
                hit = int(row["target_hit"])
                local_max, top5_score = row["target_local_max"], row["target_top5_score"]
                hits, new, lost = (row[field] for field in ("effective_hit_ids", "newly_detected_ids", "lost_ids"))
                fp, net, added, removed = (int(row[field]) for field in
                    ("fp", "extra_net_fp", "new_fp_locations", "ceased_fp_locations"))
                locked_candidates = [p for p in gpt_candidates if p["alias"] == alias and p["arm"] == arm]
                assert len(locked_candidates) == 5
                assert sum(int(p["called"]) for p in locked_candidates if not p["matched"]) == fp
                candidate_fields = ("candidate", "rank", "x", "y", "instance", "z_mm", "score", "called", "matched")
                alarms.extend(dict(**tag, **{key: p[key] for key in candidate_fields}) for p in locked_candidates)
            else:
                rows, probability = items["detection"][arm]
                matched, fp_rows, compatible, assignments = eval_arm(rows, case_refs, target)
                added, removed = fp_difference(raw_fp, fp_rows, target_row)
                fp = len(fp_rows)
                net = fp - len(raw_fp)
                hit = int(target in matched)
                hits, new, lost = ("|".join(sorted(ids)) for ids in
                                   (matched, matched - raw_hits, raw_hits - matched))
                local_max = maximum(probability, geom, target_row)
                top5_score = compatible["score"] if compatible else ""
                for row in rows:
                    name = row["candidate_id"]
                    alarms.append(dict(**tag, candidate=name, rank=row["rank"], x=row["x"], y=row["y"],
                           instance=row["dicom_instance"], z_mm=row["slice_z_mm"], score=row["score"],
                           called=int(float(row["score"]) >= THRESHOLD), matched=assignments.get(name, "")))
                if arm in ("raw", "routine_slab"):
                    key = "raw" if arm == "raw" else "hybrid"
                    control = anchor["slab_control"]
                    assert hit == int(control[f"{key}_target_hit"]) and fp == int(control[f"{key}_fp"])
                    assert abs(float(control[f"{key}_target_local_max"]) - local_max) < 1e-7
            detection.append(dict(**tag, target_hit=hit, local_max=local_max, top5_score=top5_score,
                   matched_ids=hits, new_ids=new, lost_ids=lost, fp=fp, raw_fp=len(raw_fp), net_fp=net,
                   new_fp_locations=added, ceased_fp_locations=removed))
            for finding in case_refs:
                r = finding["lesion"]
                comparisons.append(dict(**tag, finding=r, diagnosis=finding["diagnosis"],
                                         hit=int(r in hits.split("|")), raw_hit=int(r in raw_hits)))
    return sorted(detection, key=lambda row: (row["target"], ARMS.index(row["arm"]))), comparisons, alarms


def contrast(anchors, data, refs):
    refs_by_lesion = {r["lesion"]: r for r in refs}
    rows = []
    for alias, anchor in anchors.items():
        case, target = anchor["case"], anchor["target"]
        items = data[alias]
        mask = nib.load(BASE / "feedback-study-v2/whole/organ" / (case + ".nii.gz"))
        inputs = {arm: nib.load(path) for arm, path in items["image"].items()}
        raw, routine = inputs["raw"], inputs["routine_slab"]
        assert all(image.shape == raw.shape and np.allclose(image.affine, raw.affine, rtol=0, atol=1e-4)
                   for image in [mask, *inputs.values()])
        ref = refs_by_lesion[target]
        x, y, radius, sx, sy = (float(ref[k]) for k in ("x", "y", "radius", "sx", "sy"))
        xx, yy = np.ogrid[:raw.shape[0], :raw.shape[1]]
        distance_mm = np.hypot((xx - x) * sx, (yy - y) * sy)
        distance_px = np.hypot(xx - x, yy - y)
        core = distance_mm <= 5
        for panel in items["manifest"]["panels"]:
            z, instance = panel["z_index"], panel["dicom_instance"]
            liver = np.asanyarray(mask.dataobj[:, :, z]) > 0
            ring = (distance_mm >= 14) & (distance_mm <= 19) & liver
            shape = (distance_px <= 1.5 * radius) & liver
            assert ring.sum() >= 30
            routine_plane = np.asarray(routine.dataobj[:, :, z], dtype=np.float32)
            for arm in ARMS:
                image = np.asarray(inputs[arm].dataobj[:, :, z], dtype=np.float32)
                stats = measure.statistics(image, routine_plane, core, ring, shape)
                rows.append(dict(target=target, alias=alias, case=case, arm=arm, instance=instance,
                                 offset=instance-int(ref["instance"]), ring_pixels=int(ring.sum()), **stats))
    return sorted(rows, key=lambda row: (row["target"], row["instance"], ARMS.index(row["arm"])))


def report(detection, contrast_rows):
    display = dict(raw="原始低剂量", founddiff="FoundDiff", direct1="GPT Image 直接增强 第1次",
                   direct2="GPT Image 直接增强 第2次", guided1="GPT Image Astra 指导 第1次",
                   guided2="GPT Image Astra 指导 第2次", routine_slab="同范围常规剂量替换")
    groups = defaultdict(list)
    for row in detection:
        groups[row["arm"]].append(row)
    summary = []
    for arm in ARMS:
        rows = groups[arm]
        summary.append(dict(arm=arm, target_hits=sum(r["target_hit"] for r in rows),
                     targets="|".join(r["target"] for r in rows if r["target_hit"]),
                     lost_original=sum(len(r["lost_ids"].split("|")) for r in rows if r["lost_ids"]),
                     lost_ids="|".join(r["lost_ids"] for r in rows if r["lost_ids"]),
                     fp=sum(r["fp"] for r in rows), net_fp=sum(r["net_fp"] for r in rows),
                     new_fp_locations=sum(r["new_fp_locations"] for r in rows),
                     ceased_fp_locations=sum(r["ceased_fp_locations"] for r in rows)))
    save(RESULTS / "组别汇总.csv", summary)
    report_lines = ["FoundDiff 在四处漏检转移灶上的同范围对照", "",
       "四个预选目标来自两位 AAPM Mayo 2016 患者。四层常规剂量替换可检出这些目标。每个目标单独处理同一组四层。只以低剂量 HU 作为 FoundDiff 输入，使用作者公开 model-400.pt 中的 EMA 和 DA-CLIP（文件内 step 300000）。使用作者两步采样的设置，全切片写回浮点 HU。超出模型范围 −1000 至 2000 HU 的像素保留原值。所有剩余切片逐体素核对。",
       f"整卷使用同一个冻结 AtlasNet，重新提取五个候选，固定阈值 {THRESHOLD:.14f}。每组的计数按四个替换任务汇总。阈值以上且与官方标注未匹配的候选计为误报。对照低剂量时，以三维距离 10 mm、层向距离 8 mm 以内配对已有误报，再计新增位置。GPT Image 保留历史各两次结果。候选封存后再用标注匹配和测量。", "",
       "组别｜找回/4｜找回目标｜丢失原有检出｜整卷误报合计｜新增位置｜消失位置"]
    for row in summary:
        report_lines.append(f"{display[row['arm']]}｜{row['target_hits']}｜{row['targets'] or '—'}｜{row['lost_original']}｜{row['fp']}｜{row['new_fp_locations']}｜{row['ceased_fp_locations']}")
    report_lines += ["", "关键层固定 5 mm 病灶中心圆及 14–19 mm 肝内环。灰度差为肝内环与病灶中心的 HU 中位数之差，正值表示病灶中心更暗。局部噪声用肝内环高通残差的稳健 MAD 估计，仍可能含细节和纹理。GPT Image 比较回写后的 HU 等效值。",
                     "", "病灶｜组别｜目标局部 AtlasNet 最高分｜命中｜灰度差 HU｜高通 MAD HU"]
    indexed = {(r["target"], r["arm"]): r for r in contrast_rows if r["offset"] == 0}
    for row in detection:
        r = indexed[(row["target"], row["arm"])]
        report_lines.append(f"{row['target']}｜{display[row['arm']]}｜{float(row['local_max']):.6f}｜{row['target_hit']}｜{r['signed_gap']:.2f}｜{r['rim_highpass_mad']:.2f}")
    report_lines += ["", "同一患者可有多处目标，本表用于配对开发实验。作者未公开足以核对本研究两位患者预训练重叠的名单。"]
    report_path = RESULTS / "FoundDiff四处病灶对照报告.txt"
    report_path.write_text("\n".join(report_lines) + "\n")
    print(*report_lines, sep="\n", flush=True)


def main():
    anchors = read(GPT / "admin/anchors.json")
    data = freeze_inputs(anchors, checked_previous())
    refs = table(BASE / "blind-astra-v1/results/reference.csv")
    detection, lesions, alarms = summarize_detection(anchors, data, refs)
    noise = contrast(anchors, data, refs)
    assert len(detection) == len(ARMS) * 4 and len(noise) == len(detection) * 4
    assert len(alarms) == len(detection) * 5
    assert sum(int(row["target_hit"]) for row in detection if row["arm"] == "routine_slab") == 4
    for name, rows in (("逐灶检测对照.csv", detection), ("整卷病灶匹配.csv", lesions),
                       ("AtlasNet候选和报警位置.csv", alarms), ("四层HU差与局部噪声.csv", noise)):
        save(RESULTS / name, rows)
    report(detection, noise)
    dump(RESULTS / "complete.json", {"threshold": THRESHOLD,
        "candidate_receipt_sha256": digest(ROOT / "admin/candidates_frozen.json"),
        "files": {item.name: digest(item) for item in RESULTS.iterdir() if item.suffix in (".csv", ".txt")}})


if __name__ == "__main__":
    main()

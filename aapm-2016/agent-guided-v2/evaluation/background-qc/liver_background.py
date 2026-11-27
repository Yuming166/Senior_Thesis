"""Post-unblinding sensitivity analysis of the previously fixed axial annulus.

Run under detectors-v1/.venv. For example, segment with
CUDA_VISIBLE_DEVICES=1 python liver_background.py U1 U3 U4
and then write the comparison table with python liver_background.py --summarize.
Each raw volume supplies one liver mask shared by all processing arms.
"""
import argparse
import csv
import math
import os
from pathlib import Path

BASE = Path(__file__).resolve().parent
STUDY = BASE.parents[1]
ARMS = ("raw", "baseline", "single", "multi_strong", "multi_review")
CASES = ("U1", "U3", "U4")


def segment(aliases):
    os.environ["TOTALSEG_HOME_DIR"] = str(BASE / ("config-" + os.environ.get("CUDA_VISIBLE_DEVICES", "local")))
    os.environ["TOTALSEG_WEIGHTS_PATH"] = str(STUDY.parent / "detectors-v1/weights/models")
    os.environ["nnUNet_compile"] = "False"
    for setting in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS"):
        os.environ[setting] = "2"
    import nibabel as nib
    import numpy as np
    from totalsegmentator.config import setup_totalseg, set_config_key
    from totalsegmentator.map_to_binary import class_map
    from totalsegmentator.python_api import get_task_config, totalsegmentator

    setup_totalseg()
    set_config_key("send_usage_stats", False)
    set_config_key("statistics_disclaimer_shown", True)
    settings = get_task_config("total", fast=True, quiet=True)
    assert settings["task_id"] == 297 and settings["resample"] == 3
    liver_id = next(k for k, name in class_map["total"].items() if name == "liver")
    for alias in aliases:
        destination = BASE / f"{alias}-liver.nii.gz"
        if destination.is_file():
            continue
        source = nib.load(STUDY / "model_input" / f"{alias}-full.nii.gz")
        print(alias, "raw-volume liver segmentation", flush=True)
        labels = totalsegmentator(source, task="total", fast=True, ml=True, device="gpu",
                                  nr_thr_resamp=2, nr_thr_saving=1, quiet=True)
        assert source.shape == labels.shape and np.allclose(source.affine, labels.affine, atol=1e-3)
        mask = np.asarray(labels.dataobj) == liver_id
        assert mask.sum() > 1000
        header = source.header.copy()
        header.set_data_dtype(np.uint8)
        partial = BASE / f"{alias}-liver.partial.nii.gz"
        nib.save(nib.Nifti1Image(mask.astype(np.uint8), source.affine, header), partial)
        partial.replace(destination)
        print(alias, int(mask.sum()), "liver voxels", flush=True)


def summarize():
    import nibabel as nib
    import numpy as np

    rows = []
    with (STUDY / "admin/labels.csv").open(encoding="utf-8-sig") as file:
        marks = [r for r in csv.DictReader(file) if r["status"] == "verified_center" and float(r["z_offset_mm"]) == 0]
    assert {m["alias"] for m in marks} == set(CASES)
    for mark in marks:
        alias = mark["alias"]
        x, y, radius = (float(mark[key]) for key in ("x", "y", "radius"))
        with np.load(STUDY / "model_input" / f"{alias}.npz") as inputs:
            raw = inputs["low"][3]
            k = int(inputs["center_index"])
        liver = nib.load(BASE / f"{alias}-liver.nii.gz")
        original = nib.load(STUDY / "model_input" / f"{alias}-full.nii.gz")
        assert liver.shape == original.shape and np.allclose(liver.affine, original.affine, atol=1e-3)
        assert np.array_equal(np.asarray(original.dataobj[:, :, k]).T, raw)
        liver_plane = np.asarray(liver.dataobj[:, :, k]).T.astype(bool)
        yy, xx = np.indices(raw.shape)
        distance = np.hypot(xx - x, yy - y)
        core = distance <= max(2, round(.55 * radius))
        ring = (distance >= math.ceil(1.3 * radius)) & (distance <= round(2.05 * radius))
        kept = ring & liver_plane
        assert kept.any() and core.any()
        for arm in ARMS:
            image = raw if arm == "raw" else np.load(STUDY / "render" / f"{alias}-{arm}.npy", mmap_mode="r")[2]
            core_hu = image[core].mean(dtype=np.float64)
            ring_hu = image[ring].mean(dtype=np.float64)
            hepatic_hu = image[kept].mean(dtype=np.float64)
            rows.append({
                "alias": alias, "lesion": mark["lesion"], "arm": arm,
                "ring_pixels": int(ring.sum()), "ring_pixels_in_liver": int(kept.sum()),
                "ring_percent_in_liver": round(100 * kept.sum() / ring.sum(), 3),
                "fixed_core_mean_HU": round(core_hu, 3),
                "whole_ring_mean_HU": round(ring_hu, 3),
                "liver_ring_mean_HU": round(hepatic_hu, 3),
                "whole_ring_minus_fixed_core_HU": round(ring_hu - core_hu, 3),
                "liver_ring_minus_fixed_core_HU": round(hepatic_hu - core_hu, 3),
                "analysis_note": "揭盲后敏感性分析。原全卷总分割模型297的肝内环带可含血管等结构，圆核按原定义。",
            })
    destination = BASE.parent / "肝内背景敏感性分析.csv"
    temporary = destination.with_suffix(".partial.csv")
    with temporary.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("aliases", nargs="*", metavar="ALIAS")
    parser.add_argument("--summarize", action="store_true")
    args = parser.parse_args()
    if args.summarize:
        summarize()
    elif args.aliases and all(a in CASES for a in args.aliases):
        segment(args.aliases)
    else:
        parser.error("supply U1, U3, and/or U4, or --summarize")

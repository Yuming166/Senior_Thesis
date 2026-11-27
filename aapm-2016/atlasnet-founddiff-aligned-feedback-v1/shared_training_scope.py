"""Test fixed three-plane replacements for training lesions detected only at routine dose."""
import argparse
from concurrent.futures import ThreadPoolExecutor

import nibabel as nib
import numpy as np

from shared_common import OUT, cohorts, locate, protocol, read, save, sha, write_rows
from shared_jobs import atlas, complete
from shared_joint import write_ct
from shared_score import describe, freeze
from shared_training_screen import cases


def prepare(case, arm, row):
    native = locate(case)
    low_path = native/"founddiff.nii"
    high_path = native/"routine.nii"
    low_hash = read(low_path.with_suffix(".json"))["sha256"]
    high_hash = read(native/"pair_verified.json")["archive_sha256"]["routine"]
    assert sha(low_path) == low_hash and sha(high_path) == high_hash
    low, high = nib.load(low_path), nib.load(high_path)
    assert low.shape == high.shape and np.array_equal(low.affine, high.affine)
    sx, sy, _ = low.header.get_zooms()[:3]
    x, y, z = (int(round(float(row[f"native_{axis}"]))) for axis in "xyz")
    hx, hy = (round(16/size) for size in (sx, sy))
    box = (slice(x-hx, x+hx), slice(y-hy, y+hy), slice(z-1, z+2))
    assert all(0 <= s.start < s.stop <= n for s, n in zip(box, low.shape))
    result = low.get_fdata(dtype=np.float32)
    background = result[box].copy()
    wx, wy = [np.minimum(np.minimum(np.arange(1, n+1), np.arange(n, 0, -1))/3, 1).astype(np.float32)
              for n in (2*hx, 2*hy)]
    weight = wx[:, None, None]*wy[None, :, None]
    result[box] = background+weight*(np.asarray(high.dataobj[box], dtype=np.float32)-background)
    write_ct(arm, case, result, low,
             dict(training_only=True, target=row["lesion"], background_sha256=low_hash,
                  routine_sha256=high_hash, nominal_inplane_width_mm=32, taper_pixels=3,
                  support_xyz=[[s.start, s.stop] for s in box]))


def score(case, arm, target, baseline, wider_ids):
    p = freeze(case, arm, "train")
    assert p
    summary, details, _ = describe(case, arm, "train", p)
    lesion = next(x for x in details if x["lesion"] == target)
    hits = {x["lesion"] for x in details if x["hit_top5"]}
    wide = {x["lesion"] for x in details if x["hit_top50"]}
    original = set(filter(None, baseline["top5_hit_ids"].split("|")))
    return dict(case=case, lesion=target, top5_recovered=lesion["hit_top5"],
                top50_recovered=lesion["hit_top50"], best_rank=lesion["best_eligible_rank"],
                best_score=lesion["best_eligible_score"], native_probability=lesion["native_probability_in_annotation"],
                top5_alarms_before=baseline["top5_unmatched"], top5_alarms_after=summary["top5_unmatched"],
                top50_alarms_before=baseline["top50_unmatched"], top50_alarms_after=summary["top50_unmatched"],
                top5_lost="|".join(sorted(original-hits)), top50_lost="|".join(sorted(wider_ids-wide)))


def run(gpu, part):
    protocol()
    group = cases()[part::2]
    tasks = []
    with ThreadPoolExecutor(max_workers=3) as exports:
        for case in group:
            assert case in cohorts()["train"]
            f, r = (freeze(case, a, "train") for a in ("founddiff", "routine"))
            assert f and r
            before, f_rows, annotation = describe(case, "founddiff", "train", f)
            _, r_rows, _ = describe(case, "routine", "train", r)
            existing = {x["lesion"] for x in f_rows if x["hit_top5"]}
            wider = {x["lesion"] for x in f_rows if x["hit_top50"]}
            candidates = {x["lesion"] for x in r_rows
                          if x["diagnosis"] == "Cancer (metastasis)" and x["hit_top5"] and x["lesion"] not in existing}
            for row in annotation:
                target = row["lesion"]
                if target not in candidates:
                    continue
                arm = f"screen-scope-{target}"
                future = None
                if not complete(case, arm):
                    prepare(case, arm, row)
                    atlas(case, arm, "infer", gpu)
                    future = exports.submit(atlas, case, arm, "export", gpu)
                tasks.append((case, arm, target, before, wider, future))
        output = []
        for case, arm, target, before, wider, future in tasks:
            if future:
                future.result()
            result = score(case, arm, target, before, wider)
            output.append(result)
            print(result, flush=True)
    write_rows(OUT/"results"/f"训练灶同范围筛查_{part}.csv", output)
    save(OUT/"admin"/f"training_scope_part{part}.json",
         dict(cases=group, eligible_lesions=[x["lesion"] for x in output]))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("gpu", type=int)
    cli.add_argument("part", type=int)
    args = cli.parse_args()
    run(args.gpu, args.part)

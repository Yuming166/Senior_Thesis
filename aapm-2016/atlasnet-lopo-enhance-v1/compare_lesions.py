"""Compare independently extracted AtlasNet candidate tables at the same observed FP rate."""
import argparse
import csv
import importlib.util
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path

import nibabel as nib
import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
DATA = HERE.parent
RAW = HERE / "raw/primary.csv"
TARGET_FP = 10


def load_module(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def read_json(path):
    return json.loads(path.read_bytes())


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def load_arm(atlas, path, cases, metadata):
    # Each arm contributes its own coordinates, scores and hard/peak assignments.
    pts = atlas.read_points(path, cases, metadata)
    if Counter(p["pid"] for p in pts) != {pid: 5 for pid in cases}:
        raise ValueError(f"{path}: expected 5 candidates in each of the 10 patients")
    for pid in cases:
        group = [p for p in pts if p["pid"] == pid]
        if sorted(p["rank"] for p in group) != [1, 2, 3, 4, 5]:
            raise ValueError(f"{path}: inconsistent ranks for {pid}")
    for p in pts:
        p["atlas_score"] = float(p["score"])
        if not math.isfinite(p["atlas_score"]) or not 0 <= p["atlas_score"] <= 1:
            raise ValueError(f"{path}: invalid native probability")
        if not math.isclose(p["z_mm"], float(p["slice_z_mm"]), rel_tol=0, abs_tol=0.015):
            raise ValueError(f"{path}: mismatched patient/slice geometry")
    return sorted(pts, key=lambda p: (p["pid"], p["rank"]))


def compare(arms, out):
    ev = load_module(DATA / "atlasnet-lopo-head-v1/evaluation/evaluate.py")
    locked = read_json(DATA / "atlasnet-ld-blind-v1/candidates/frozen.json")
    hashes = {label: ev.sha(path) for label, path in arms.items()}
    if hashes["raw"] != locked["files"]["primary.csv"]:
        raise ValueError("The raw comparator differs from the blindly locked baseline")
    if ev.source_hashes() != read_json(ev.HERE / "evaluator-lock.json")["sha256"]:
        raise ValueError("Raw scoring protocol or reference table has changed")
    cases = locked["cohort"]
    atlas = load_module(ev.OLD_SCORER)
    ct = DATA / "detectors-v1/ct"
    meta = {pid: (nib.load(ct / f"{pid}.nii"), np.asarray(read_json(ct / f"{pid}.json")["z_mm"])) for pid in cases}
    pts = {label: load_arm(atlas, path, cases, meta) for label, path in arms.items()}
    if {label: ev.sha(path) for label, path in arms.items()} != hashes:
        raise ValueError("Candidate input changed during evaluation")
    refs = [dict(g, alias=g["case"]) for g in ev.read_csv(ev.REF)]
    assert len(refs) == len({g["lesion"] for g in refs}) == 31
    curves = {label: ev.curve(atlas, ev.ExactAudit(rows, cases, refs), rows, refs, cases, "atlas")
              for label, rows in pts.items()}
    achievable = set.intersection(*({s["fp"] for s in series} for series in curves.values()))
    common_fp = max(fp for fp in achievable if fp <= TARGET_FP)
    decisions = {label: max((s for s in series if s["fp"] == common_fp), key=lambda s: s["tp"])
                 for label, series in curves.items()}
    per_lesion = []
    for g in refs:
        gid = g["lesion"]
        row = dict(patient=g["case"], lesion=gid, diagnosis=g["diagnosis"])
        raw_hit = gid in decisions["raw"]["inv"]
        for label, s in decisions.items():
            candidate = s["inv"].get(gid, "")
            row[label+"_hit"] = int(bool(candidate))
            row[label+"_candidate"] = candidate
            if label != "raw":
                state = {(False, True): "gained", (True, False): "lost", (True, True): "retained", (False, False): "missed"}
                row[label+"_vs_raw"] = state[raw_hit, bool(candidate)]
        per_lesion.append(row)

    per_case, per_category = [], []
    summary = dict(patients=cases, reference_count=len(refs), target_total_fp=TARGET_FP,
                   common_total_fp=common_fp, target_fp_per_patient=TARGET_FP/len(cases),
                   common_fp_per_patient=common_fp/len(cases), exact_target_attained=common_fp == TARGET_FP,
                   protocol="Pooled out-of-fold empirical FROC; thresholds inclusive; one-to-one matching repeated after thresholding. Operational FP = calls unmatched to the available reference.",
                   candidate_sha256=hashes, by_arm={})
    raw_hits = set(decisions["raw"]["inv"])
    diagnoses = sorted({g["diagnosis"] for g in refs})
    for label, s in decisions.items():
        all_hits = set(s["inv"])
        summary["by_arm"][label] = dict(**ev.metrics(s, refs, cases), gained_vs_raw=sorted(all_hits-raw_hits),
                                        lost_vs_raw=sorted(raw_hits-all_hits))
        for pid in cases:
            gids = {g["lesion"] for g in refs if g["case"] == pid}
            selected = sum(p["candidate_id"] in s["calls"] for p in pts[label] if p["pid"] == pid)
            hits = len(gids & all_hits)
            per_case.append(dict(arm=label, patient=pid, reference=len(gids), calls=selected, tp=hits,
                                 fp=selected-hits, fn=len(gids)-hits))
        assert sum(p["fp"] for p in per_case if p["arm"] == label) == common_fp
        assert sum(p["tp"] for p in per_case if p["arm"] == label) == len(all_hits)
        for dx in diagnoses:
            gids = {g["lesion"] for g in refs if g["diagnosis"] == dx}
            found = gids & all_hits
            per_category.append(dict(arm=label, diagnosis=dx, reference=len(gids), tp=len(found), fn=len(gids-found),
                                     sensitivity=len(found)/len(gids), gained_vs_raw="|".join(sorted(found-raw_hits)),
                                     lost_vs_raw="|".join(sorted((raw_hits & gids)-all_hits))))
    # Keep the reports aligned when recreating them. Complete data are first staged together.
    import tempfile
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out, prefix=".scoring-") as tmp:
        stage = Path(tmp)
        write_csv(stage / "per_lesion.csv", per_lesion)
        write_csv(stage / "per_case.csv", per_case)
        write_csv(stage / "diagnosis.csv", per_category)
        (stage / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False)+"\n")
        for name in ("per_lesion.csv", "per_case.csv", "diagnosis.csv", "summary.json"):
            (stage / name).replace(out / name)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=RAW)
    parser.add_argument("--arm", metavar="NAME=PRIMARY.CSV", action="append", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    arms = {"raw": args.raw}
    for entry in args.arm:
        name, sep, path = entry.partition("=")
        if not sep or not path or not re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]*", name) or name in arms:
            parser.error(f"Invalid or duplicate arm: {entry}")
        arms[name] = Path(path)
    summary = compare(arms, args.out)
    print(f'Empirical common FP/patient = {summary["common_fp_per_patient"]:.1f}; target attained = {summary["exact_target_attained"]}')
    for name, result in summary["by_arm"].items():
        print(name, "TP", result["tp"], "FP", result["fp"], "gained", result["gained_vs_raw"], "lost", result["lost_vs_raw"])


if __name__ == "__main__":
    main()

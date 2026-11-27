"""Select convex score weights on nested OOF training cases and apply to sealed outer predictions."""
import csv
import hashlib
import importlib.util
import itertools
import json
import math
import os
import subprocess
import sys
import tempfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
DATA = STUDY.parent
PREVIOUS = DATA / "atlasnet-lopo-head-v1" / "heads"
INNER = STUDY / "inner"
PRIMARY = DATA / "atlasnet-ld-blind-v1" / "candidates" / "primary.csv"
REFERENCE = DATA / "blind-astra-v1" / "results" / "reference.csv"
SCORER = DATA / "blind-astra-v1" / "code" / "score.py"
PROTOCOL_HASH = "ab1c3f1908ffdc3d667774745d22ce3444c67d8acb96ac36d35526cfb547bd27"
PREVIOUS_HASH = "cf2b6aa71fc4e1e3f04f769f33611514bee0ed3a79a350370c7522f8a63d73f6"
OUTPUT_FIELDS = ("pid", "candidate_id", "x", "y", "z", "baseline_score", "head_score",
                 "fusion_score", "w_head", "baseline_cal_call", "fusion_cal_call", "head_cal_call")
BUDGETS = (5, 9, 18)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_hash(path, expected):
    if sha(path) != expected:
        raise ValueError(f"Hash mismatch for {path}")


def read_json(path):
    return json.loads(path.read_bytes())


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def read_rows(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def write_rows(path, rows, fields):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def blend(baseline, head, w):
    return (1.0 - w) * baseline + w * head


def stage_folds(work, cases):
    # This administrative operation creates isolated inputs. It makes no fitting decisions.
    references = read_rows(REFERENCE)
    primary = read_rows(PRIMARY)
    nested = read_rows(INNER / "inner_oof.csv")
    by_id = {(c["pid"], c["candidate_id"]): c for c in primary}
    assert len(primary) == len(by_id) == 50
    assert Counter(c["pid"] for c in primary) == {pid: 5 for pid in cases}
    assert set(r["case"] for r in references) <= set(cases)
    assert len(references) == len({r["lesion"] for r in references}) == 31
    assert set(row["outer_pid"] for row in nested) == set(cases)
    assert len(nested) == len({(row["outer_pid"], row["inner_pid"], row["candidate_id"])
                               for row in nested}) == 450
    for outer in cases:
        folder = work / outer
        folder.mkdir()
        training = [pid for pid in cases if pid != outer]
        fold_rows = []
        for row in nested:
            if row["outer_pid"] != outer:
                continue
            pid = row["inner_pid"]
            assert pid in training
            c = by_id[pid, row["candidate_id"]]
            assert all(float(row[k]) == float(c[k]) for k in ("x", "y", "z"))
            baseline, head = float(row["baseline_score"]), float(row["head_score"])
            assert baseline == float(c["score"]) and 0.0 <= baseline <= 1.0 and 0.0 <= head <= 1.0
            fold_rows.append(dict(alias=pid, candidate=c["candidate_id"], x=c["x"], y=c["y"],
                                  z_mm=c["slice_z_mm"], baseline=baseline, head=head))
        assert Counter(r["alias"] for r in fold_rows) == {pid: 5 for pid in training}
        write_json(folder / "scores.json", sorted(fold_rows, key=lambda r: (r["alias"], r["candidate"])))
        for pid in training:
            # Geometry and opaque local IDs suffice for matching. Histology is not used.
            local = []
            for r in references:
                if r["case"] == pid:
                    geom = {k: r[k] for k in ("x", "y", "radius", "sx", "z_mm")}
                    local.append(dict(geom, alias=pid, lesion=f"{pid}-{len(local)}"))
            write_json(folder / f"{pid}-references.json", local)
    return by_id


def get_matcher():
    sys.path.insert(0, str(SCORER.parent))
    spec = importlib.util.spec_from_file_location("frozen_matcher", SCORER)
    original = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(original)
    return original.match


def subset_counts(rows, refs, match):
    # Count distinct one-to-one matches once per possible called subset of the five candidate IDs.
    counts = []
    for mask in range(1 << len(rows)):
        called = [c for i, c in enumerate(rows) if mask & (1 << i)]
        counts.append(len(match(called, refs, None)))
    return counts


def threshold_points(training, scores, lookup):
    points = [dict(threshold=None, train_matched=0, train_unmatched=0, train_selected=0)]
    ordered = sorted(scores, reverse=True)
    masks = {pid: 0 for pid in training}
    count = 0
    for score, tied in itertools.groupby(ordered, key=lambda entry: entry[0]):
        for _, pid, index in tied:
            masks[pid] |= 1 << index
            count += 1
        tp = sum(lookup[pid][masks[pid]] for pid in training)
        points.append(dict(threshold=score, train_matched=tp, train_unmatched=count-tp,
                           train_selected=count))
    assert count == 45
    return points


def best_point(points, budget):
    return max((p for p in points if p["train_unmatched"] <= budget),
               key=lambda p: (p["train_matched"], p["train_unmatched"],
                              math.inf if p["threshold"] is None else p["threshold"]))


def fit_outer(folder, outer, training):
    assert len(set(training)) == len(training) == 9 and outer not in training
    assert {p.name for p in folder.glob("*-references.json")} == {
        f"{pid}-references.json" for pid in training}
    rows = read_json(folder / "scores.json")
    assert Counter(r["alias"] for r in rows) == {pid: 5 for pid in training}
    match = get_matcher()
    lookup, case_rows, reference_hashes = {}, {}, {}
    n_refs = 0
    for pid in training:
        case_rows[pid] = [r for r in rows if r["alias"] == pid]
        ref_path = folder / f"{pid}-references.json"
        refs = read_json(ref_path)
        assert all(r["alias"] == pid for r in refs)
        reference_hashes[pid] = sha(ref_path)
        n_refs += len(refs)
        lookup[pid] = subset_counts(case_rows[pid], refs, match)
    grid = []
    for k in range(21):
        w = k / 20.0
        scores = [(blend(c["baseline"], c["head"], w), pid, i)
                  for pid in training for i, c in enumerate(case_rows[pid])]
        points = threshold_points(training, scores, lookup)
        best = {str(b): best_point(points, b) for b in BUDGETS}
        grid.append(dict(weight_index=k, w_head=w, best_by_fp_budget=best,
                         threshold_count_with_empty=len(points),
                         primary_tp=best["9"]["train_matched"],
                         secondary_tp_sum=best["5"]["train_matched"] + best["18"]["train_matched"]))
    selected = max(grid, key=lambda d: (d["primary_tp"], d["secondary_tp_sum"], -d["weight_index"]))
    write_json(folder / "decision.json", dict(
        outer_pid=outer, training_pids=training, validation_candidates=len(rows),
        validation_references=n_refs, training_rows_sha256=sha(folder / "scores.json"),
        training_reference_shards_sha256=reference_hashes,
        weight_index=selected["weight_index"], w_head=selected["w_head"],
        fusion_calibration=selected["best_by_fp_budget"]["9"],
        baseline_calibration=grid[0]["best_by_fp_budget"]["9"], grid=grid))


def call(score, cutoff):
    return int(cutoff is not None and score >= cutoff)


def apply_weights(folds, by_id):
    # Open the prior held-out predictions only after all ten fitting processes have finished.
    previous_folds = {f["held_out_pid"]: f for f in read_json(PREVIOUS / "folds.json")}
    previous_rows = read_rows(PREVIOUS / "oof.csv")
    assert len(previous_rows) == 50 and {(r["pid"], r["candidate_id"]) for r in previous_rows} == set(by_id)
    by_fold = {f["outer_pid"]: f for f in folds}
    out = []
    for r in previous_rows:
        pid = r["pid"]
        geometry = by_id[pid, r["candidate_id"]]
        assert all(geometry[k] == r[k] for k in ("x", "y", "z"))
        assert float(geometry["score"]) == float(r["baseline_score"])
        dec = by_fold[pid]
        assert dec["training_pids"] == previous_folds[pid]["training_pids"]
        assert dec["baseline_calibration"] == previous_folds[pid]["baseline_calibration"]
        b, h, w = float(r["baseline_score"]), float(r["head_score"]), dec["w_head"]
        assert 0 <= b <= 1 and 0 <= h <= 1
        s = blend(b, h, w)
        bcall = call(b, dec["baseline_calibration"]["threshold"])
        assert bcall == int(r["baseline_cal_call"])
        assert call(h, previous_folds[pid]["head_calibration"]["threshold"]) == int(r["head_cal_call"])
        out.append(dict(r, w_head=w, fusion_score=s, baseline_cal_call=bcall,
                        fusion_cal_call=call(s, dec["fusion_calibration"]["threshold"])))
    return out


def run():
    check_hash(HERE / "selection_lock.json", PROTOCOL_HASH)
    check_hash(PREVIOUS / "frozen.json", PREVIOUS_HASH)
    prior, inner = (read_json(p / "frozen.json") for p in (PREVIOUS, INNER))
    for path, digest in prior["inputs_sha256"].items():
        check_hash(Path(path), digest)
    for base, manifest in [(PREVIOUS, prior), (INNER, inner)]:
        for name, digest in manifest["files"].items():
            check_hash(base / name, digest)
    assert inner["previous_heads_receipt_sha256"] == PREVIOUS_HASH
    assert inner["inner_oof_sha256"] == inner["files"]["inner_oof.csv"]
    assert prior["oof_sha256"] == prior["files"]["oof.csv"]
    check_hash(INNER / "generate.py", inner["implementation_sha256"])
    cases = prior["cohort"]
    assert len(cases) == len(set(cases)) == 10 and inner["cohort"] == cases
    with tempfile.TemporaryDirectory(dir=HERE) as temp:
        work = Path(temp)
        originals = stage_folds(work, cases)
        folds = []
        for held in cases:
            training = [pid for pid in cases if pid != held]
            subprocess.run([sys.executable, "-B", str(HERE / "fit.py"), "--fold",
                            str(work / held), held, *training], check=True)
            folds.append(read_json(work / held / "decision.json"))
        write_json(work / "folds.json", folds)
        rows = apply_weights(folds, originals)
        write_rows(work / "oof.csv", rows, OUTPUT_FIELDS)
        flat = []
        for d in folds:
            for g in d["grid"]:
                row = dict(outer_pid=d["outer_pid"], weight_index=g["weight_index"], w_head=g["w_head"],
                           selected=int(g["weight_index"] == d["weight_index"]),
                           primary_tp=g["primary_tp"], secondary_tp_sum=g["secondary_tp_sum"])
                for b in BUDGETS:
                    for k, v in g["best_by_fp_budget"][str(b)].items():
                        row[f"{k}_budget{b}"] = v
                flat.append(row)
        write_rows(work / "weight_grid.csv", flat, list(flat[0]))
        outputs = {n: sha(work / n) for n in ("folds.json", "weight_grid.csv", "oof.csv")}
        frozen = dict(frozen_utc=datetime.now(timezone.utc).isoformat(), cohort=cases, outer_folds=10,
                      oof_rows=len(rows), oof_sha256=outputs["oof.csv"], files=outputs,
                      implementation_sha256=sha(HERE / "fit.py"), protocol_sha256=PROTOCOL_HASH,
                      inner_manifest_sha256=sha(INNER / "frozen.json"), inner_oof_sha256=inner["inner_oof_sha256"],
                      previous_manifest_sha256=PREVIOUS_HASH, previous_oof_sha256=prior["oof_sha256"],
                      source_geometry_sha256=prior["inputs_sha256"][str(PRIMARY)],
                      reference_sha256=prior["inputs_sha256"][str(REFERENCE)],
                      matcher_sha256=prior["inputs_sha256"][str(SCORER)],
                      weights={d["outer_pid"]:d["w_head"] for d in folds},
                      calibration={d["outer_pid"]:{k:d[k] for k in ("validation_candidates",
                                   "validation_references", "baseline_calibration", "fusion_calibration")}
                                   for d in folds},
                      head_cal_call="Unchanged prior historical head-only calibration; not an inner-OOF head cutoff.",
                      held_out_scoring="Five original frozen rows per case, matched by patient and candidate ID; ten separate 9-case fits. Each fit process receives only nine training reference shards and 45 corresponding inner held-out scores.")
        if (HERE / "frozen.json").exists():
            previous = read_json(HERE / "frozen.json")
            assert {k:v for k,v in previous.items() if k!="frozen_utc"} == {k:v for k,v in frozen.items() if k!="frozen_utc"}
            for name, digest in outputs.items():
                check_hash(HERE / name, digest)
            print("Replay reproduced every decision, weight-grid record and held-out score byte-for-byte.")
            return
        write_json(work / "frozen.json", frozen)
        for name in [*outputs, "frozen.json"]:
            os.replace(work / name, HERE / name)
        print(f"Frozen {len(rows)} held-out rows, {len(flat)} weight-grid rows. SHA256 {outputs['oof.csv']}")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--fold":
        fit_outer(Path(sys.argv[2]), sys.argv[3], sys.argv[4:])
    else:
        run()

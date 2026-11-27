"""Evaluate a locked score table, globally thresholded on exactly the 50 original points."""
import csv
import hashlib
import itertools
import json
import math
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
FEATURES = HERE.parent / "features"
DATA = HERE.parent.parent
ORIGINAL = DATA / "atlasnet-ld-blind-v1"
REFERENCE = DATA / "blind-astra-v1/results/reference.csv"
ARMS = ["baseline_score", "combined_score", "ld_evidence"]
BUDGETS = [5, 10, 20, 42]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(name, data):
    temp = HERE / (name + ".part")
    with temp.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)
    temp.replace(HERE / name)


def write_json(name, data):
    temp = HERE / (name + ".part")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temp.replace(HERE / name)


def options(c, refs):
    # Native x/y use the annotated pixel radius. Axial separation is in mm.
    eligible = [(None, 0.)]
    for g in refs:
        if c["pid"] != g["case"]:
            continue
        radius = float(g["radius"])
        radial = math.hypot(float(c["x"]) - float(g["x"]), float(c["y"]) - float(g["y"])) / radius
        axial = abs(float(c["slice_z_mm"]) - float(g["z_mm"])) / max(3., min(8., radius * float(g["sx"])))
        if radial <= 1. and axial <= 1.:
            eligible.append((g["lesion"], math.hypot(radial, axial)))
    return eligible


def match(selected, cases, edges):
    # At most five points per case. Exhaustively maximize cardinality and then minimize normalized cost.
    matches = {}
    for case in cases:
        ids = [c["candidate_id"] for c in selected if c["pid"] == case]
        best_key = None
        for assignment in itertools.product(*(edges[cid] for cid in ids)):
            hits = {cid: lid for cid, (lid, _) in zip(ids, assignment) if lid}
            if len(set(hits.values())) != len(hits):
                continue
            key = (-len(hits), sum(cost for _, cost in assignment), tuple(sorted(hits.items())))
            if best_key is None or key < best_key:
                best_key = key
        matches.update(best_key[-1])
    return matches


def check_and_load():
    lock = json.loads((HERE / "evaluation-lock.json").read_text())
    for name, sha in lock["sha256"].items():
        if digest(HERE / name) != sha:
            raise ValueError(f"Evaluation lock mismatch: {name}")
    score_path = FEATURES / "scores.csv"
    score_lock = json.loads((FEATURES / "frozen.json").read_text())
    if digest(score_path) != score_lock["scores_sha256"]:
        raise ValueError("Feature score lock mismatch")
    native_path = ORIGINAL / "candidates/primary.csv"
    manifest = json.loads((ORIGINAL / "candidates/frozen.json").read_text())
    if digest(native_path) != manifest["files"]["primary.csv"]:
        raise ValueError("Original points do not match original manifest")
    native = rows(native_path)
    new_scores = rows(score_path)
    by_id = {r["candidate_id"]: r for r in new_scores}
    cases = sorted(manifest["cohort"])
    assert len(cases) == 10 and len(native) == len(new_scores) == len(by_id) == 50
    assert Counter(r["pid"] for r in native) == {pid: 5 for pid in cases}
    assert {r["candidate_id"] for r in native} == set(by_id)
    for c in native:
        new = by_id[c["candidate_id"]]
        assert c["pid"] == new["pid"]
        assert all(math.isclose(float(c[k]), float(new[k]), rel_tol=0, abs_tol=1e-8) for k in ("x","y","z"))
        assert math.isclose(float(c["score"]), float(new["baseline_score"]), rel_tol=1e-12, abs_tol=1e-14)
        c.update({k: float(new[k]) for k in ARMS})
        c["baseline_score"] = float(c["score"])
        assert all(math.isfinite(c[k]) for k in ARMS)
    refs = rows(REFERENCE)
    assert len(refs) == len({g["lesion"] for g in refs}) == 31
    assert {g["case"] for g in refs} <= set(cases)
    return native, refs, cases


def make_point(selected, hits, arm, threshold):
    tp = len(hits)
    fp = len(selected) - tp
    return dict(score=arm, threshold=threshold, n_kept=len(selected), tp=tp, fp=fp,
                fn=31-tp, fp_per_case=fp/10, sensitivity=tp/31, precision=tp/len(selected) if selected else "",
                cases_with_hits=len({r["pid"] for r in selected if r["candidate_id"] in hits}),
                hit_lesions="|".join(sorted(hits.values())), matched_candidates="|".join(sorted(hits)))


def main():
    candidates, refs, cases = check_and_load()
    edges = {c["candidate_id"]: options(c, refs) for c in candidates}
    full_hits = match(candidates, cases, edges)
    published = rows(ORIGINAL / "evaluation/scored_candidates.csv")
    old_hits = {r["candidate"]: r["matched_lesion"] for r in published
                if r["arm"] == "primary_top5" and r["matched_lesion"]}
    assert len(full_hits) == 8 and full_hits == old_hits
    curves, points, by_case, primary_hits = [], [], [], {}
    for arm in ARMS:
        thresholds = [math.inf, *sorted({c[arm] for c in candidates}, reverse=True)]
        snapshots = []
        for threshold in thresholds:
            selected = [c for c in candidates if c[arm] >= threshold]
            hits = match(selected, cases, edges)
            point = make_point(selected, hits, arm, threshold)
            curves.append(point)
            snapshots.append((point, selected, hits))
        assert all(p[0]["fp"] <= q[0]["fp"] and p[0]["tp"] <= q[0]["tp"]
                   for p, q in zip(snapshots, snapshots[1:]))
        for budget in BUDGETS:
            # The loosest feasible threshold includes ties and attains the upper envelope.
            feasible = [entry for entry in snapshots if entry[0]["fp"] <= budget]
            point, selected, hits = feasible[-1]
            assert point["tp"] == max(p["tp"] for p, _, _ in feasible)
            points.append(dict(budget_fp=budget, budget_fp_per_case=budget / 10, **point))
            if budget == 10:
                primary_hits[arm] = set(hits.values())
            for case in cases:
                cs = [c for c in selected if c["pid"] == case]
                gs = [g["lesion"] for g in refs if g["case"] == case]
                ch = {c["candidate_id"]: hits[c["candidate_id"]] for c in cs if c["candidate_id"] in hits}
                by_case.append(dict(score=arm, budget_fp=budget, pid=case, n_ref=len(gs), n_kept=len(cs),
                                    tp=len(ch), fp=len(cs)-len(ch), fn=len(gs)-len(ch), hit_lesions="|".join(sorted(ch.values())),
                                    missed_lesions="|".join(sorted(set(gs)-set(ch.values()))),
                                    matching="|".join(k+"="+v for k,v in sorted(ch.items()))))
            assert sum(r["tp"] for r in by_case[-10:]) == point["tp"]
            assert sum(r["fp"] for r in by_case[-10:]) == point["fp"]
    write_csv("froc_all_thresholds.csv", curves)
    write_csv("froc_points.csv", points)
    write_csv("froc_cases.csv", by_case)
    a, b = primary_hits["baseline_score"], primary_hits["combined_score"]
    result = dict(original_points=50, cases=10, annotated_lesions=31, all_points_tp=8, all_points_fp=42,
                  scores_sha256=digest(FEATURES / "scores.csv"), rule_lock_sha256=digest(HERE / "evaluation-lock.json"),
                  primary_budget_fp=10, gains=sorted(b-a), losses=sorted(a-b), retained=sorted(a&b))
    write_json("comparison.json", result)
    print(json.dumps(points))
    print(json.dumps(result))


if __name__ == "__main__":
    main()

"""Evaluate the three prespecified absolute decision rules on the same frozen points."""
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True
import evaluate as ev


def main():
    here = Path(__file__).resolve().parent
    lock = json.loads((here / "decision-lock.json").read_text())
    assert all(ev.digest(here / name) == sha for name, sha in lock["sha256"].items())
    candidates, refs, cases = ev.check_and_load()
    exported = {r["candidate_id"]: r for r in ev.rows(ev.FEATURES / "scores.csv")}
    assert all((exported[c["candidate_id"]]["decision"] == "supported") == (c["combined_score"] >= 1) for c in candidates)
    edges = {c["candidate_id"]: ev.options(c, refs) for c in candidates}
    fixed = [
        ("baseline_score", ">0.5", [c for c in candidates if c["baseline_score"] > .5]),
        ("combined_score", ">=1", [c for c in candidates if exported[c["candidate_id"]]["decision"] == "supported"]),
        ("ld_evidence", ">=1", [c for c in candidates if c["ld_evidence"] >= 1]),
    ]
    points, details, baseline_hits = [], [], set()
    for arm, threshold, selected in fixed:
        hits = ev.match(selected, cases, edges)
        lesions = set(hits.values())
        if arm == "baseline_score":
            baseline_hits = lesions
        point = ev.make_point(selected, hits, arm, threshold)
        points.append(dict(**point, gained_vs_baseline="|".join(sorted(lesions-baseline_hits)),
                           lost_vs_baseline="|".join(sorted(baseline_hits-lesions))))
        selected_ids = {c["candidate_id"] for c in selected}
        for c in candidates:
            cid = c["candidate_id"]
            details.append(dict(arm=arm, threshold=threshold, pid=c["pid"], candidate_id=cid, score=c[arm],
                                kept=int(cid in selected_ids), matched_lesion=hits.get(cid,""),
                                unmatched=int(cid in selected_ids and cid not in hits)))
    ev.write_csv("fixed_calls.csv", points)
    ev.write_csv("fixed_call_candidates.csv", details)
    print(json.dumps(points))


if __name__ == "__main__":
    main()

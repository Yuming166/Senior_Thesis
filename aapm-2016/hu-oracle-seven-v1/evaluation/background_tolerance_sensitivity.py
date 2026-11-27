"""Supplementary matched-background alarms using the frozen positive-lesion matching tolerance."""
from collections import defaultdict
from pathlib import Path
import csv
import json
import math


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def main():
    output = Path(__file__).resolve().parent
    study = output.parent
    data = study.parent
    baseline = data / "hu-agent-paired-v3" / "cad" / "results" / "scored_candidates.csv"
    candidates = [row for row in read(baseline) if row["arm"] == "baseline"]
    candidates.extend(read(study / "cad" / "results" / "scored_candidates.csv"))
    sites = json.loads((study / "sites" / "sites.json").read_text())["cases"]
    references = {row["lesion"]: row for row in read(data / "blind-astra-v1" / "results" / "reference.csv")}
    arms = ("baseline", "target_strong", "target_weak", "sham_strong", "sham_weak")
    models = ("clip_universal", "liver_lesions", "liver_vessels")
    unmatched = defaultdict(list)
    for row in candidates:
        if not row["matched_lesion"]:
            unmatched[row["case"],row["arm"],row["model"]].append(row)
    table = []
    for case, pairs in sites.items():
        for site in pairs:
            ref = references[site["id"]]
            sx, sy = float(ref["sx"]), float(ref["sy"])
            assert sx == sy
            z_mm = float(ref["z_mm"])
            radius_mm = float(ref["radius"]) * sx
            tolerance_z = max(3., min(8., radius_mm))
            for model in models:
                was_positive = False
                for arm in arms:
                    hits = []
                    for cand in unmatched[case,arm,model]:
                        dx_mm = (float(cand["x"]) - site["sham_x"]) * sx
                        dy_mm = (float(cand["y"]) - site["sham_y"]) * sy
                        dxy = math.hypot(dx_mm,dy_mm)
                        dz = abs(float(cand["z_mm"]) - z_mm)
                        if dxy <= radius_mm and dz <= tolerance_z:
                            hits.append((cand["candidate"], dxy, dz))
                    if arm == "baseline":
                        was_positive = bool(hits)
                    table.append(dict(
                        analysis="supplementary_diagnostic_tolerance", case=case, paired_lesion=site["id"],
                        arm=arm, model=model, radius_xy_mm=round(radius_mm,5), tolerance_z_mm=round(tolerance_z,5),
                        unmatched_alarm_count=len(hits), candidate_ids="|".join(h[0] for h in hits),
                        xy_errors_mm="|".join(f"{h[1]:.4f}" for h in hits), z_errors_mm="|".join(f"{h[2]:.3f}" for h in hits),
                        site_model_baseline_alarm=int(was_positive),
                        newly_alarming_site=int(bool(hits) and not was_positive),
                        lost_baseline_site_alarm=int(was_positive and not hits)))
    assert len(table)==105
    path = output / "与病灶同容差的背景报警.csv"
    tmp = path.with_suffix(".tmp")
    with tmp.open("w",encoding="utf-8-sig",newline="") as fh:
        writer = csv.DictWriter(fh,fieldnames=table[0].keys())
        writer.writeheader()
        writer.writerows(table)
    tmp.replace(path)
    for row in table:
        if row["unmatched_alarm_count"] or row["lost_baseline_site_alarm"]:
            print(row["arm"],row["paired_lesion"],row["model"],row["candidate_ids"],row["xy_errors_mm"],row["z_errors_mm"])


if __name__ == "__main__":
    main()

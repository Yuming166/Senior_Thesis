"""Apply the prespecified low-dose-only acceptance rules to raw registered display metrics."""
import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
OLD = ROOT.parent / "astra-gptimage-contrast-v2"
RUNS = ("quant1", "quant2", "fb1", "fb2", "repeat1", "repeat2")


def metrics(name):
    base = (OLD if name.startswith("quant") else ROOT) / "reconstruction" / name
    quality = json.loads((base / "qc.json").read_text())
    if not quality["arm_pass"]:
        return {"geometry_pass": False}
    with (base / "contrast.csv").open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    assert [int(r["instance"]) for r in rows] == [128, 129, 130, 131]
    def vals(key):
        return [float(r[key]) for r in rows]
    def errors(region):
        return [abs(a-b) for a,b in zip(vals("display_source_"+region),vals("display_output_"+region),strict=True)]
    center, ring = errors("center"), errors("ring")
    inbox = vals("display_in_90_110")
    return {
        "geometry_pass":True, "delta_mae":mean(vals("display_abs_error")),
        "center_mae":mean(center), "ring_mae":mean(ring),
        "retention":mean(vals("display_retention_pct")), "delta_in_range":int(sum(inbox)),
        "all_in_range":sum(bool(ok) and c<=5 and r<=5 for ok,c,r in zip(inbox,center,ring,strict=True)),
        "hf_ratio":mean(a/b for a,b in zip(vals("display_output_hf"),vals("display_source_hf"),strict=True)),
        "hu_delta_mae":mean(vals("native_abs_error")),
    }


def main():
    stats = {name:metrics(name) for name in RUNS}
    choices={}
    for index in (1,2):
        start=f"quant{index}"
        s=stats[start]
        assert s["geometry_pass"] and s["all_in_range"]<4
        for mode in ("fb","repeat"):
            attempt=f"{mode}{index}"
            m=stats[attempt]
            checks={"geometry_pass":m["geometry_pass"]}
            if m["geometry_pass"]:
                checks.update(delta_closer=m["delta_mae"]<s["delta_mae"],
                              center_no_worse=m["center_mae"]<=s["center_mae"],
                              ring_no_worse=m["ring_mae"]<=s["ring_mae"],
                              hf_below_ceiling=m["hf_ratio"]<=.90)
            choices[attempt]={"initial":start,"chosen":attempt if all(checks.values()) else start,"checks":checks}
    out={"written_utc":datetime.now(timezone.utc).isoformat(),"metrics":stats,"choices":choices,
         "frozen_protocol_sha256":hashlib.sha256((ROOT/"protocol/design.txt").read_bytes()).hexdigest()}
    p=ROOT/"selection/choices.json"
    if p.exists():
        previous=json.loads(p.read_text())
        assert previous["choices"]==choices and previous["metrics"]==stats
        return
    temp=p.with_suffix(".tmp")
    temp.write_text(json.dumps(out,ensure_ascii=False,indent=2)+"\n")
    temp.replace(p)


if __name__=="__main__":
    main()

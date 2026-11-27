"""Keep measured operating-point outcomes distinct from retrospective candidate scores."""
import csv
import json
from pathlib import Path

WORK = Path(__file__).resolve().parents[1]
HERE = WORK / "detection"
OLD = WORK.parent / "astra-gptimage-feedback-v3" / "detection"
OPTION_NAMES = {
    "raw":"原始低剂量", "routine_four":"仅四层换常规剂量", "routine":"整卷常规剂量",
    "quant1":"定量初稿一", "quant2":"定量初稿二", "fb1":"反馈重试一",
    "fb2":"反馈重试二", "repeat1":"无反馈重抽一", "repeat2":"无反馈重抽二",
}

def table(path):
    with path.open(encoding="utf-8-sig") as port:
        return list(csv.DictReader(port))


def main():
    control = json.loads((HERE / "all.json").read_text())
    previous = json.loads((OLD / "all.json").read_text())
    t = control["threshold"]
    assert t == previous["threshold"] == 0.5754687786102295
    digest = json.loads((HERE / "routine_four/frozen.json").read_text())
    qc = json.loads((WORK / "reconstruction/routine_four/qc.json").read_text())
    assert digest["input_sha256"] == qc["output_sha256"] and qc["unchanged_plane_count"]==230
    outcomes = {r["arm"]:r for r in previous["arms"]}
    outcomes.update({r["arm"]:r for r in control["arms"]})
    current = table(HERE / "all_lesions.csv")
    old = table(OLD / "all_lesions.csv")
    local = {r["arm"]:float(r["cylinder_max"]) for r in table(HERE / "target_cylinder_scores.csv")}
    assert set(outcomes)==set(OPTION_NAMES)==set(local)
    data=[]
    for arm, name in OPTION_NAMES.items():
        r=outcomes[arm]
        src=current if arm in {"raw","routine_four","routine"} else old
        selected=[v for v in src if v["arm"]==arm]
        assert len(selected)==4
        assert sum(int(q["hit"]) for q in selected)==r["tp"]
        target=next(v for v in selected if v["lesion"]=="L143_3")
        score=target["max_top5_score_in_tolerance"]
        assert bool(target["in_tolerance_top5"])==bool(score)
        assert int(target["hit"])==r["target_hit"]
        data.append(dict(arm=arm, input=name, tp=r["tp"], fp=r["fp"], hits=r["hit_ids"],
                         target_hit=r["target_hit"], target_in_top5=int(bool(score)),
                         top5_target_score=score, target_local_max=local[arm]))
    out=WORK/"results"
    with (out/"同范围替换与既有对照.csv").open("w",encoding="utf-8-sig",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=data[0],lineterminator="\n")
        writer.writeheader()
        writer.writerows(data)
    print(*data,sep="\n")


if __name__=="__main__":
    main()

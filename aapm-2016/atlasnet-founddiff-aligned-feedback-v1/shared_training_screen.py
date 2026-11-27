"""Summarize the distinct training lesions by available mechanistic evidence."""
import argparse

from shared_common import OUT,TCIA,csv_rows,locate,protocol,read,write_rows
from shared_score import describe,freeze


def all_targets():
    targets=[r for r in csv_rows(TCIA/"results/37例逐灶临床标注关联.csv") if
              r["split"]=="train" and r["diagnosis_code"]=="200"]
    assert len(targets)==39 and len({r["case"] for r in targets})==10
    return targets


def cases():
    return sorted({r["case"] for r in all_targets()}-{"L071","L175","L229"})


def sweep():
    protocol()
    result={}
    verified={}
    for case in sorted({r["case"] for r in all_targets()}):
        q=OUT/"results"/(case+"_geometry.csv")
        if not q.is_file():
            q=TCIA/"results"/(case+"_截图定位核验.csv")
        if q.is_file():
            verified.update({r["lesion"]:r["matched"]=="True" for r in csv_rows(q)})
        points={a:freeze(case,a,"train") for a in ("founddiff","routine")}
        if not all(points.values()):
            continue
        result[case]={}
        for a,p in points.items():
            _,rows,_=describe(case,a,"train",p)
            result[case][a]={r["lesion"]:r["hit_top5"] for r in rows}
    registered={r["lesion"]:r for r in csv_rows(TCIA/"results/真实转移灶机制分层.csv")}
    scoped={r["lesion"]:r for file in (OUT/"results").glob("训练灶同范围筛查_*.csv") for r in csv_rows(file)}
    previous_scopes={}
    for case in {r["case"] for r in registered.values()}:
        for path in locate(case).glob("scope*.json"):
            previous_scopes[read(path)["target"]]=path.stem
    previous_scores={(r["lesion"],r["arm"]):r for r in csv_rows(OUT/"results"/"train_per_lesion.csv")
                     if r["arm"].startswith("scope")}
    profile=[]
    for row in all_targets():
        p=row["case"]
        l=row["lesion"]
        fd=result.get(p,{}).get("founddiff",{}).get(l)
        full=result.get(p,{}).get("routine",{}).get(l)
        narrow,wide="",""
        if l in registered:
            previous=registered[l]
            role=previous["role"]
            if previous["local_reference_tested"]=="1":
                narrow=previous["local_reference_recovered"]
                known=previous_scores.get((l,previous_scopes[l]))
                if known:
                    assert narrow==known["hit_top5"]
                    wide=known["hit_top50"]
        elif not verified.get(l):
            role="screenshot_review_pending"
        elif fd is None or full is None:
            role="whole_volume_dose_comparison_pending"
        elif fd:
            role="already_visible_protection"
        elif full:
            trial=scoped.get(l)
            if trial:
                narrow,wide=trial["top5_recovered"],trial["top50_recovered"]
                role="qualified_local_recovery_positive" if narrow=="1" else "scope_reference_not_recovered"
            else:
                role="routine_only_scope_test_pending"
        else:
            role="detector_misses_on_routine"
        profile.append(dict(case=p,lesion=l,geometry_verified=int(verified.get(l,False)),founddiff_top5=fd,
                            routine_top5=full,scope_top5=narrow,scope_top50=wide,
                            role=role,validation_or_test_used=False))
    write_rows(OUT/"results/39处训练转移灶分层.csv",profile)
    print(len(verified),len(result),flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--pending",action="store_true")
    opts=cli.parse_args()
    if opts.pending:
        print(" ".join(cases()))
    else:
        sweep()

"""Summarize completed, frozen evaluations without pooling different patient subsets."""
from statistics import mean
from collections import Counter

from shared_common import OUT,ARMS,cohorts,csv_rows,read

NAMES={"fidelity_300":"纯保真300步","response_300":"响应反馈300步","features_300":"任务特征300步",
       "joint":"两处联合常规剂量替换","founddiff":"FoundDiff","fidelity_time":"等耗时纯保真",
       "fidelity_match_response":"纯保真匹配响应耗时","fidelity_match_features":"纯保真匹配特征耗时",
       "constrained_300":"输出结构约束校准"}
VALIDATION_ARMS=("founddiff","fidelity_time","response_300","features_300")
TRAINING_ROLES={
    "already_visible_protection":"FoundDiff 已检出",
    "detector_misses_on_routine":"两种剂量读出均漏检",
    "routine_only_scope_test_pending":"仅常规剂量检出，待同范围核验",
    "whole_volume_dose_comparison_pending":"待整卷剂量比较",
    "screenshot_review_pending":"待截图定位核验",
    "qualified_local_recovery_positive":"同范围常规剂量替换可找回",
    "scope_reference_not_recovered":"单处同范围替换未在前5找回",
}


def optional(p):
    return csv_rows(p) if p.is_file() else []


def main():
    here=OUT/"results"
    patient_groups=cohorts()
    expected=set(patient_groups["validation"])
    training=optional(here/"train_whole.csv")
    holdout=optional(here/"validation_whole.csv")
    z=read(OUT/"admin/validation_geometry.json")
    train=read(OUT/"admin/train_geometry.json")
    lines=["两处真实转移灶的共享模型与盲整卷评价","",
          "所有训练分支在 L229 两处已知位置共用一套权重，输入是低剂量及由低剂量生成的 FoundDiff。先执行共同的 10 步保真更新，再比较 0、25、100、300 步。",
          f"验证患者 {len(expected)} 位，已确认 {sum(p.get('metastases_verified',0) for p in z.values())} 处转移灶、{sum(p.get('verified',0) for p in z.values())} 处全部诊断标注。"
          f"训练组截图位置已确认 {sum(p.get('metastases_verified',0) for p in train.values())} 处转移灶。",
          "8 位验证患者中有 3 位含已核验转移灶。L193 和 L221 无工作表病灶记录，未确认为阴性。L212_5 囊肿未通过预先沿用的截图定位核验。",
          "验证整卷只读取低剂量派生图和自动肝掩膜。配对常规剂量和病灶位置用于离线评分。",
          "前5候选沿用0.57547固定阈值。50候选池与前5共用提取规则，另在验证集汇报同未匹配报警预算下的描述性敏感度。","",
          "L229病例、前5正式命中、前5未匹配报警、50候选命中数"]
    for r in training:
        if r["case"]=="L229":
            arm=r["arm"]
            lines.append(f"{NAMES.get(arm,arm)}｜{r['top5_hit_ids'] or '无'}｜{r['top5_unmatched']}｜{r['top50_metastases']}")
    lines.extend(["","第300次更新的学习成本与局部配对MAE，单位HU"])
    for a in ARMS:
        records=[x for x in optional(here/(a+"_curves.csv")) if x["step"]=="300"]
        opt=optional(here/(a+"_updates.csv"))
        lines.append(f"{a}｜更新秒数 {float(records[0]['effective_update_seconds']):.2f}｜具有梯度的反馈 {sum(float(x['grad_ratio'])>0 for x in opt)}｜"+
                     "，".join(f"{x['lesion']} {float(x['mae']):.2f}" for x in records))
    equal=OUT/"admin/equal_time.json"
    if equal.exists():
        for a,q in read(equal).items():
            b=optional(here/f"fidelity_match_{a}_curves.csv")
            lines.append(f"匹配{a}耗时纯保真｜{q['updates']}步｜{q['update_seconds']:.2f}秒｜"+
                         "，".join(f"{x['lesion']} {float(x['mae']):.3f}" for x in b))
    c=OUT/"admin/output_constraints.json"
    if c.exists():
        a=read(c)
        lines.extend(["","输出误差约束原型",
            f"对纯保真到响应模型的5个权重插值点检查实际加权HU回写后的误差。约束作用于中心、背景、层间误差。在两处训练定位选出的混合比例为 {a['globally_selected_mix']}。"])
        if a["globally_selected_mix"]==1:
            lines.append("所选权重与响应反馈组相同，未在验证集重复计为一组。")
    lines.extend(["","同一批验证患者采用固定阈值时的转移灶检出数，以及每例未匹配报警"])
    complete={}
    for a in VALIDATION_ARMS:
        rows=[x for x in holdout if x["arm"]==a]
        if {r["case"] for r in rows}!=expected:
            lines.append(f"{a}｜已评分 {len(rows)}/{len(expected)}")
            continue
        complete[a]=rows
        hits=sum(int(t["top5_metastases"]) for t in rows)
        a5=mean(int(t["top5_unmatched"]) for t in rows)
        k50=sum(int(t["top50_metastases"]) for t in rows)
        a50=mean(int(t["top50_unmatched"]) for t in rows)
        lines.append(f"{NAMES.get(a,a)}｜{hits} 处/例均 {a5:.2f} 报警｜{k50} 处/例均 {a50:.2f} 报警")
    lesion_rows=optional(here/"validation_per_lesion.csv")
    for key, label in (("hit_top5","前5"),("hit_top50","前50")):
        hits={a:{r["lesion"] for r in lesion_rows if r["arm"]==a
                  and r["diagnosis"]=="Cancer (metastasis)" and r[key]=="1"} for a in complete}
        if "founddiff" in hits:
            for a in VALIDATION_ARMS[1:]:
                if a in hits:
                    added="、".join(sorted(hits[a]-hits["founddiff"])) or "无"
                    lost="、".join(sorted(hits["founddiff"]-hits[a])) or "无"
                    lines.append(f"{NAMES[a]} {label}相对FoundDiff｜新增 {added}｜丢失 {lost}")
    b=optional(here/"验证集相同报警预算.csv")
    if b:
        lines.extend(["","同等预算比较，格式为每例报警预算 → 检出数（实际每例未匹配报警）"])
    for a in VALIDATION_ARMS:
        found=[x for x in b if x["arm"]==a]
        if found:
            entries="，".join(f"{r['unmatched_budget']}→{r['metastases_found']}（{r['actual_unmatched']}）" for r in found)
            lines.append(f"{NAMES[a]}｜{entries}")
    structural=optional(here/"验证集整肝结构误差.csv")
    if structural:
        lines.extend(["","自动肝掩膜内按病例平均的配对 HU 误差"])
        for a in VALIDATION_ARMS:
            rr=[r for r in structural if r["arm"]==a]
            if {r["case"] for r in rr}==expected:
                hu=mean(float(r["liver_hu_mae"]) for r in rr)
                z_hu=mean(float(r["liver_slice_gradient_hu_mae"]) for r in rr)
                lines.append(f"{NAMES[a]}｜整肝 MAE {hu:.2f} HU｜层间差分 MAE {z_hu:.2f} HU")
    ind=sum((optional(p) for p in sorted(here.glob("independent_L*.csv"))),[])
    if ind:
        lines.extend(["","独立 CLIP-Driven Universal 模型采用默认分割读出"])
    for a in VALIDATION_ARMS:
        rows=[r for r in ind if r["arm"]==a and r["case"] in expected]
        if {r["case"] for r in rows}==expected:
            lines.append(f"{NAMES[a]}｜转移灶 {sum(int(x['metastases_found']) for x in rows)}/10｜"
                         f"未匹配报警每例 {mean(int(r['unmatched']) for r in rows):.2f}")
    def metastasis_hits(arm):
        confirmed={x["lesion"] for x in lesion_rows if x["diagnosis"]=="Cancer (metastasis)"}
        return {loc for x in ind if x["arm"]==arm for loc in x["hit_ids"].split("|") if loc in confirmed}
    if len(ind)==len(expected)*len(VALIDATION_ARMS):
        base_hits=metastasis_hits("founddiff")
        for a in VALIDATION_ARMS[1:]:
            hits=metastasis_hits(a)
            added="、".join(sorted(hits-base_hits)) or "无"
            lost="、".join(sorted(base_hits-hits)) or "无"
            lines.append(f"{NAMES[a]} 相对FoundDiff｜新增 {added}｜丢失 {lost}")
    if (here/"39处训练转移灶分层.csv").is_file():
        rows=optional(here/"39处训练转移灶分层.csv")
        lines.extend(["",f"训练集证据分层（{len({r['case'] for r in rows})} 位阳性患者，{len(rows)} 处转移灶）"])
        known=[r for r in rows if r["founddiff_top5"] in ("0","1") and r["routine_top5"] in ("0","1")]
        routine_only=[r for r in known if r["founddiff_top5"]=="0" and r["routine_top5"]=="1"]
        lines.append(f"完成配对整卷筛查 {len(known)} 处，常规剂量独有检出 {len(routine_only)} 处，来自 {len({r['case'] for r in routine_only})} 位患者。")
        for role,n in Counter(r["role"] for r in rows).items():
            lines.append(f"{TRAINING_ROLES.get(role,role)}｜{n} 处")
        compared=[r for r in rows if r.get("scope_top50") in ("0","1")]
        if compared:
            ids="、".join(r["lesion"] for r in compared if r["scope_top50"]=="1")
            lines.append(f"已做同范围替换 {len(compared)} 处。在统一50候选及固定阈值下找回 {ids or '无'}。")
    to=here/"共享校正器实验报告.txt"
    to.write_text("\n".join(lines)+"\n")
    print(to)


if __name__=="__main__":
    main()

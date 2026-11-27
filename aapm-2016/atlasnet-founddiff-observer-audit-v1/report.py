"""Summarize the verified training feedback audit and paired-data expansion."""
from study import ROOT,digest,dump,read,table,THRESHOLD

R=ROOT/"results"
DATA=ROOT/"data-expansion"


def main():
    stage=read(ROOT/"admin/complete.json")
    assert all(digest(R/n)==sha for n,sha in stage["files"].items())
    assert digest(ROOT/"admin/candidates_frozen.json")==stage["frozen_candidate_sha256"]
    count=table(R/"独立病灶训练覆盖.csv")
    assert len(count)==11
    true_strata=table(R/"训练患者正式读出分层.csv")
    assert len(true_strata)==11
    positive=sum(int(r["reference_supported_positive_push"]) for r in count)
    assert positive==15
    targets=[r["lesion"] for r in true_strata if r["routine"]=="1" and r["founddiff"]=="0"]
    approx=table(R/"训练反馈方向汇总.csv")
    responses=table(R/"训练代理与整卷连续响应.csv")
    rmatch=table(R/"训练患者整卷逐灶.csv")
    alarms=table(R/"训练患者整卷报警.csv")
    quant=table(R/"实际HU改变量.csv")
    fitted=table(R/"少病例拟合检查点.csv")
    missed=table(R/"实际漏检囊肿拟合检查点.csv")
    grad=table(R/"梯度核验.csv")
    cases=read(DATA/"下载与配对核验.json")["verified"]
    controls=table(DATA/"肝脏与血管采样掩膜.csv")
    assert len(cases)==len(controls)==4
    assert len({r["case"] for r in cases})==4
    meta=read(DATA/"source.json")
    endings=max(int(r["step"]) for r in fitted)
    missed_step=max(int(r["step"]) for r in missed)
    protocol=read(ROOT/"fit/plan.json")
    miss=read(ROOT/"fit/missed_plan.json")
    patch_ids=[(p["item_id"],p["lesion_id"]) for p in protocol["patches"]]+[(miss["patch"],miss["lesion"])]
    probes={r["patch"] for r in responses if r["arm"].startswith("fit_")}
    assert probes=={k for k,_ in patch_ids}
    oldpos=[x for x in grad if x["stratum"]=="lesion_region" and x["arm"]=="task"]
    final_missed={r["arm"]:r for r in missed if int(r["step"])==missed_step}
    missing_alarms={r["arm"]:r for r in alarms if r["case"]==miss["case"]}
    lines=["FoundDiff 小块观察器与整卷读出审计","",
      f"上轮六位训练患者包含 11 处独立标注，其中 5 处转移灶。360 次更新中，病灶、肝实质和血管各选 120 次，各调用观察器 40 次。只有 {positive} 次病灶更新实际向更强的配对参考响应推进，涉及 7 处标注、其中 3 处转移灶。血管和肝实质为自动掩膜内的采样类别，明确正常病例另有 L109 和 L333。",
      "按固定整卷阈值，常规剂量命中而 FoundDiff 漏检的是 "+ "、".join(targets)+"。这三处均为囊肿。",
      "", "小块与整卷连续变化的对照",
      "同一个物理 ROI 对照。整卷原生概率先反算 logit 并采样到同一网格，再用与小块相同的 top-k 汇总。大于 0.25 logit 作为有方向的改善门槛。独立病灶对重复训练块取中位数。",
      "样本｜常规剂量整卷高于 FoundDiff｜小块同向上升｜小块反向下降｜小块变化小｜Spearman"]
    for q in approx:
        if q["comparison"]=="routine":
            lines.append("｜".join(q[k] for k in ("group","full_up","both_up","whole_up_observer_down","whole_up_observer_small"))+
                         f"｜{float(q['spearman']):.3f}")
    lines+=["","实际漏检和已检出病例的小块拟合",
      f"先以原保真目标共同训练 240 步，再分支训练到各 {endings} 步，其中有 480 步用于两目标的直接比较。小面板含两个转移灶和 L109 确认正常病例上的血管、肝实质。原来选的两个转移灶正式整卷均已检出，另补一个常规剂量检出而 FoundDiff 漏检的囊肿。所有拟合使用原训练患者。",
      f"两个转移灶的任务分支梯度监测共 {len(oldpos)} 次，输入梯度有 {sum(float(r['input_grad'])>0 for r in oldpos)} 次非零。未观察到输出接近 ±60 HU 上限的体素。",
      "病灶｜方法｜小块 logit｜同一 ROI 整卷 pooled logit｜官方容差内最高概率｜正式候选名次｜正式命中"]
    for key,lesion in patch_ids:
        if not lesion:
            continue
        rr={(r["arm"]):r for r in rmatch if r["lesion"]==lesion}
        q={r["arm"]:r for r in responses if r["patch"]==key}
        for arm in ("founddiff","routine","routine_core","fit_fidelity","fit_task"):
            public=rr[arm]
            k=q[arm]
            lines.append(f"{lesion}｜{arm}｜{float(k['proxy_logit']):.4f}｜{float(k['whole_roi_logit']):.4f}｜{float(public['native_probability_max']):.6f}｜{public['best_eligible_rank'] or '—'}｜{public['lesion_hit']}")
    for arm in ("founddiff","routine_core","fit_fidelity","fit_task"):
        r=missing_alarms[arm]
        lines.append(f"{miss['case']}  {arm}  命中 {r['count']}/{r['known_lesions']}，未匹配报警 {r['unmatched']}。")
    lines.append(f"漏检囊肿的局部 HU 误差从 {float(missed[0]['hu_mae']):.3f} 降到纯保真 {float(final_missed['fidelity']['hu_mae']):.3f} 和加入任务项 {float(final_missed['task']['hu_mae']):.3f}。")
    lines+=["","原配对留出中的实际改变量",
            "检测感知校正减 FoundDiff 的绝对 HU，而不是与常规剂量 MAE 的差。",
            "患者｜区域｜MAE HU｜P95 HU"]
    for q in quant:
        if q["arm"]=="detection_sft":
            lines.append(f"{q['case']}｜{q['region']}｜{float(q['mae']):.3f}｜{float(q['p95']):.3f}")
    lines+=["","TCIA 配对扩容",f"腹部索引共 100 位患者。50 位有 Siemens 两剂量重建，排除官方已知重叠 13 位后，目录候选 {meta['eligible_after_crosswalk']} 位。",
            f"已直接下载和核验 {len(cases)} 对，共 {sum(c['shape'][2] for c in cases)} 层。DICOM 空间位置逐层匹配，肝脏与血管自动掩膜已完成。官方临床附件尚未取得，这四对只具备配对保真与解剖采样条件。",
            "", "下一轮实验选择",
            "局部保真拟合已在一个已知位置恢复整卷可检出性，两个拟合分支的正式命中和候选名次相同。当前证据优先支持核验观察器的正式窗口与反馈，并补充真实的弱转移灶和困难阴性。容量对照以及患者学习曲线应放在上述流程之后。",
            f"本报告使用固定 AtlasNet 阈值 {THRESHOLD:.5f}，每例保留 5 个候选。未匹配报警依赖现有标注与候选上限。少病例和已知位置囊肿只评估训练可拟合性。"]
    p=R/"训练反馈与扩容报告.txt"
    p.write_text("\n".join(lines)+"\n")
    dump(ROOT/"admin/report_manifest.json",{"report_sha256":digest(p),"results":stage["files"],
      "expansion_sha256":digest(DATA/"下载与配对核验.json"),"mask_table_sha256":digest(DATA/"肝脏与血管采样掩膜.csv")})
    print(*lines,sep="\n",flush=True)


if __name__=="__main__":
    main()

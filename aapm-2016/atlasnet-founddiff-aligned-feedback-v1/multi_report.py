"""Verify frozen outputs and summarize the completed comparisons."""
from collections import Counter
from pathlib import Path

from multi_common import ARMS, EXP, STEPS, protocol
from shared_common import OUT, cohorts, csv_rows, read, sha


NAMES={"founddiff":"FoundDiff","multi_A":"A 纯保真","multi_B":"B 保真＋恢复",
       "multi_C":"C 保真＋保留","multi_D":"D 保真＋恢复＋保留","multi_A_time":"A 等耗时纯保真",
       "response_300":"上一轮直接反馈","features_300":"上一轮任务特征","fidelity_time":"上一轮等耗时纯保真"}


def available(file):
    path=EXP/"results"/file
    return csv_rows(path) if path.is_file() else []


def operating(lines, observer, previous=False):
    prefix=observer+("_previous" if previous else "")
    rows={(r["arm"],r["operating_point"]):r for r in available(f"{prefix}_报警工作点.csv")}
    if not rows:
        return
    names=("founddiff","response_300") if previous else ("founddiff",*ARMS)
    budgets=("0.5","1.0","4.375") if observer=="clip" else ("0.5","1.0","fixed_wide")
    heading="历史 CLIP 复核" if previous else ("AtlasNet 宽候选池" if observer=="atlas" else "独立 CLIP 连通域排序")
    columns="| 组别 | ≤0.5 个/例 | ≤1 个/例 | "+("≤4.375 个/例" if observer=="clip" else "固定阈值 0.57547")+" |"
    lines.extend(["",f"## {heading}","","表中每格为检出的转移灶数及 8 例合计未匹配报警数。",
                  "",columns,"|---|---:|---:|---:|"])
    for arm in names:
        entries=[]
        for b in budgets:
            q=rows.get((arm,b))
            entries.append(f"{q['metastases']}/10（{q['unmatched_total']}）" if q else "待复测")
        lines.append("| "+" | ".join((NAMES[arm],*entries))+" |")
    if previous:
        return
    parts=available(f"{prefix}_逐灶得失.csv")
    if not parts:
        return
    lines.extend(["","相同报警预算内与等更新纯保真 A 的逐灶变化"])
    for variant in ("multi_B","multi_C","multi_D","multi_A_time"):
        for budget in budgets[:2]:
            base_hit=rows.get(("multi_A",budget))
            new_hit=rows.get((variant,budget))
            if base_hit and new_hit:
                old=set(filter(None,base_hit["hit_ids"].split("|")))
                new=set(filter(None,new_hit["hit_ids"].split("|")))
                added="、".join(sorted(new-old)) or "无"
                lost="、".join(sorted(old-new)) or "无"
                lines.append(f"- {NAMES[variant]}，{budget} 个/例预算，新检出 {added}，丢失 {lost}。")


def structure(lines, previous):
    rows=available("HU空间误差分解_previous.csv" if previous else "HU空间误差分解.csv")
    if not rows:
        return
    names=("fidelity_time","response_300","features_300") if previous else ARMS
    title="上一轮的误差空间分布" if previous else "本轮的误差空间分布"
    lines.extend(["",f"## {title}","",
                  "使用 FoundDiff 的自动肝掩膜。定位邻域依次划入基线已检出转移灶、其他真实转移灶、其他已核验发现。剩余肝区可能包含未记录的发现。",
                  "", "| 方法 | 其余肝区改动幅度（平均绝对 HU） | 其余肝区误差变化（HU） | 整肝误差变化（HU） | 既有病灶误差变化（HU） |",
                  "|---|---:|---:|---:|---:|"])
    for arm in names:
        chosen=[r for r in rows if r["arm"]==arm]
        if not chosen:
            continue
        def value(region,metric):
            r=[x for x in chosen if x["region"]==region and int(x["n"])]
            return sum(float(x[metric])*int(x["n"]) for x in r)/sum(int(x["n"]) for x in r)
        lines.append(f"| {NAMES[arm]} | {value('remaining_liver','edit_mae_hu'):.2f} | "
                     f"{value('remaining_liver','delta_mae_hu'):+.2f} | {value('whole_liver','delta_mae_hu'):+.2f} | "
                     f"{value('baseline_detected_metastasis','delta_mae_hu'):+.2f} |")


def audit():
    registry=read(EXP/"admin/sampling_manifest.json")
    groups=cohorts()
    train={r["case"] for r in registry}
    assert train<=set(groups["train"])
    assert train.isdisjoint(groups["validation"]) and train.isdisjoint(groups["test"])
    h=sha(EXP/"admin/sampling_manifest.json")
    trace=[]
    for label in ("A","B","C","D"):
        data=EXP/"admin"/f"{label}.json"
        if data.is_file():
            meta=read(data)
            assert meta["manifest_sha256"]==h and meta["updates"]==STEPS
            assert sha(Path(meta["checkpoint"]))==meta["sha256"]
            rows=available(label+"_training.csv")
            assert len(rows)==STEPS
            trace.append([(r["site"],r["scheduled"]) for r in rows])
    if trace:
        assert all(x==trace[0] for x in trace)
    if all((EXP/"admin"/f"atlas_part{i}.json").is_file() for i in (0,1)):
        for a in ARMS:
            for c in groups["validation"]:
                stamp=read(OUT/"inputs"/a/(c+".json"))
                assert stamp["blind_low_dose_only"] and not stamp["annotation_used_for_application"]
                assert set(stamp["training_patients"])==train and c not in train
                assert (OUT/"runs"/a/c/"complete.json").is_file()
            for c in groups["test"]:
                assert not (OUT/"inputs"/a/(c+".json")).exists()
    return registry


def main():
    protocol()
    registry=audit()
    categories=Counter(r["role"] for r in registry)
    lines=["# 多患者恢复与保留对照","",
           "8 位 AAPM 开发期留出患者包含来自 3 位患者的 10 处已核验转移灶。21/8/8 患者划分延续上一轮，最终测试继续封存。",
           "报警统计使用一对一物理匹配和已核验标注。无工作表记录的两例计入报警分母，临床阴阳性尚未确认。",
           "", "## 训练病例与四组设计", "",
           f"使用 {len({r['case'] for r in registry})} 位训练患者的 {len(registry)} 个局部。R 为 {categories['R']} 处，K 为 {categories['K']} 处，其他转移灶 {categories['other']} 处。另有普通肝实质、肝边缘及疑似血管丰富局部各 40 个，只参与配对保真。",
           "R 要求 FoundDiff 的对应候选未达阈值或不存在，同范围替换必须形成达到阈值的匹配。纳入 L175_4。L150_4 的 FoundDiff 宽池已匹配，归到保留层。",
           "四组以共同初始化和逐步相同的采样顺序训练。R/K 在各自阳性患者间均衡分配反馈。推理用原始低剂量、低剂量派生的 FoundDiff 和自动肝掩膜进行五层输入、三层写回。",
           "", "| 组别 | 更新数 | 更新秒数 | 有效任务损失次数 |", "|---|---:|---:|---:|"]
    for a in ARMS:
        path=EXP/"admin"/(a.removeprefix("multi_")+".json")
        if path.exists():
            row=read(path)
            lines.append(f"| {NAMES[a]} | {row['updates']} | {row['update_seconds']:.2f} | {row.get('nonzero_calls',0)} |")
    operating(lines,"atlas")
    operating(lines,"clip")
    structure(lines,False)
    mechanism=available("L160_3局部与外围干预.csv")
    if mechanism:
        lines.extend(["","## L160_3 开发期机制","","已知位置局部仅用于机制检验。固定阈值 0.57547。",
            "", "| 版本 | 匹配候选分数 | 排名 | 前 50 命中 |","|---|---:|---:|---:|"])
        versions=("FoundDiff","完整校正","仅局部修改","仅外围修改")
        for label,r in zip(versions,mechanism,strict=True):
            lines.append(f"| {label} | {float(r['best_eligible_score']):.3f} | {r['best_eligible_rank']} | {r['hit_top50']} |")
    structure(lines,True)
    operating(lines,"clip",previous=True)
    lines.extend(["","## 独立临床数据","",
                  "真实低剂量外院病例目前缺少可读取的配对影像和盲读参考。"])
    f=EXP/"admin/crlm_readable.json"
    if f.is_file():
        info=read(f)
        lines.append(f"公开 TCIA CRLM 已编制 {info['collection_count']} 例清单，并直接下载核验 {info['case']} 的完整 CT、原始分割和空间引用。该试例属于常规剂量外域读取验证。")
    (EXP/"results/多患者恢复与保留实验报告.md").write_text("\n".join(lines)+"\n")


if __name__ == "__main__":
    main()

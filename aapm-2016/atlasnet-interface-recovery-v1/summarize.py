"""Collect interface and model outcomes, and compare with the sealed GPT Image trials."""
from common import BASE,GPT,ROOT,RES,ARMS,digest,read,table,save
from collections import defaultdict

NAMES={
 "raw":"原始低剂量","low_raster":"低剂量原样往返","native_routine":"原生四层常规剂量",
 "routine_raster":"常规剂量经过显示与回写","mean_hu":"2.5D 确定性条件均值","diff_hu":"2.5D 条件残差扩散",
 "direct":"GPT Image 直接增强（既有）","guided":"GPT Image Astra 指导分支（既有）",
}


def check(phase):
    meta=read(RES/f"{phase}_complete.json")
    assert all(digest(RES/f)==sha for f,sha in meta["files"].items())
    assert meta["candidates_sha256"]==digest(ROOT/"admin"/(phase+"_candidates_frozen.json"))
    rows=table(RES/f"{phase}_逐灶对照.csv")
    assert len(rows)==16
    primary=table(RES/f"{phase}_所有候选.csv")
    for row in rows:
        detections=[r for r in primary if r["alias"]==row["alias"] and r["arm"]==row["arm"] and int(r["called"])]
        if not int(row["qc_pass"]):
            continue
        assert sum(r["matched"]==row["target"] for r in detections)==int(row["target_hit"])
        assert sum(not r["matched"] for r in detections)==int(row["fp"])
    return rows


def main():
    interface,models=[check(p) for p in ARMS]
    gpt_rows=table(GPT/"results/逐次生成和检测.csv")
    gpt_meta=read(GPT/"results/complete.json")
    assert digest(GPT/"results/逐次生成和检测.csv")==gpt_meta["hashes"]["逐次生成和检测.csv"]
    assert len(gpt_rows)==16 and all(x["status"]=="qc_pass" for x in gpt_rows)
    disjoint=interface+[r for r in models if r["arm"] in ARMS["recovery"]]
    choices=sorted({r["target"] for r in disjoint})
    by_sites=[]
    for t in choices:
        item=dict(target=t)
        for name in NAMES:
            if name in ("direct","guided"):
                subset=[r for r in gpt_rows if r["target"]==t and r["arm"]==name]
                item.update({name+"_hit":sum(int(r["target_hit"]) for r in subset),name+"_n":len(subset),
                    name+"_max_local":max(float(r["target_local_max"]) for r in subset),
                    name+"_fp":"|".join(r["fp"] for r in subset)})
                continue
            row=next(r for r in disjoint if r["target"]==t and r["arm"]==name)
            item.update({name+"_hit":row["target_hit"],name+"_n":row["qc_pass"],name+"_max_local":row["local_max"],
                         name+"_fp":row["fp"],name+"_new_fp_locations":row["new_fp_locations"],
                         name+"_lost_ids":row["lost_ids"],name+"_in_top5":int(bool(row["target_top5_rank"]))})
        by_sites.append(item)
    save(RES/"接口和CT恢复器综合对照.csv",by_sites)
    report=["四层显示与 HU 回写的接口核验，以及原生 HU 恢复器对照","",
      "两位开发集患者、四个预选目标。采用同一范围的四层输入/输出和既有 AtlasNet 候选提取、固定阈值。回写对照以原生 512 像素的低剂量源拼图及与所有 GPT 输出一致的 1254 像素对照拼图执行同一套流程。回写常规剂量是利用更高质量观测的阳性对照。两种 CT 专用恢复方式共用同一患者隔离 2.5D 检查点，只从低剂量读相邻三层预测中心，整个目标图堆的输入多两张邻层，回写只修改原四层。无新训练，无新 GPT Image 样本。","",
      "输入｜找回目标/4｜丢失已检出｜整卷未匹配报警合计｜新位置报警数｜局部最高分（按 L291_3/L291_4/L291_5/L506_2）"]
    for name,label in NAMES.items():
        if name in ("direct","guided"):
            group=[r for r in gpt_rows if r["arm"]==name]
            scores=[max(float(r["target_local_max"]) for r in group if r["target"]==t) for t in choices]
            # Display each repetition's realized alarm count rather than pooling them.
            fp="、".join(str(sum(int(r["fp"]) for r in group if int(r["draw"])==i)) for i in (1,2))
            new="、".join(str(sum(int(r["new_fp_locations"]) for r in group if int(r["draw"])==i)) for i in (1,2))
            lost="、".join(str(sum(int(r["lost_count"]) for r in group if int(r["draw"])==i)) for i in (1,2))
            hits="、".join(str(sum(int(r["target_hit"]) for r in group if int(r["draw"])==i)) for i in (1,2))
        else:
            group=[r for r in disjoint if r["arm"]==name and int(r["qc_pass"])]
            scores=[next((float(r["local_max"]) for r in group if r["target"]==t),None) for t in choices]
            fp=sum(int(r["fp"]) for r in group)
            new=sum(int(r["new_fp_locations"]) for r in group)
            lost=sum(len(r["lost_ids"].split("|")) for r in group if r["lost_ids"])
            hits=sum(int(r["target_hit"]) for r in group)
        st=", ".join(f"{s:.6f}" if s is not None else "QC失败" for s in scores)
        report.append(f"{label}｜{hits}｜{lost}｜{fp}｜{new}｜{st}")
    report+=["","目标局部最高分在官方空间容差内计算，候选和正式匹配的明细另见各阶段 CSV。未匹配报警需要结合位置迁移理解。共同阈值用于开发对照。病例数量不足以估计泛化。"]
    breakdown={
        "raw":"原始低剂量","native_routine":"原生四层常规剂量","low_raster":"低剂量原样往返",
        "routine_raster":"常规剂量完整接口","continuous_both":"连续浮点肝窗加回写权重",
        "continuous_clip":"连续浮点，仅肝窗截断差值","continuous_taper":"连续浮点，仅低剂量窗边回写权重",
        "mean_hu":"确定性恢复，保留回写权重","diff_hu":"残差扩散，保留回写权重",
        "mean_full_hu":"确定性恢复，取消回写权重","diff_full_hu":"残差扩散，取消回写权重",
    }
    for f,title in (("L506_2接口组件复核.csv","L506_2 接口拆分"),
                    ("L506_2原生恢复去回写权重.csv","L506_2 恢复器去权重对照")):
        path=RES/f
        if path.is_file():
            report+=["",title,"操作｜目标命中｜目标局部最高分｜整卷未匹配报警"]
            for row in table(path):
                report.append(f"{breakdown[row['arm']]}｜{row['target_hit']}｜{float(row['local_max']):.6f}｜{row['fp']}")
    (RES/"接口与恢复器对照报告.txt").write_text("\n".join(report)+"\n")
    print(*report[4:13],sep="\n")


if __name__=="__main__":
    main()

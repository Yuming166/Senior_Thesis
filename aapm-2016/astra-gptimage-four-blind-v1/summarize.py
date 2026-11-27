"""Produce the concise human-readable record after validating the locked numeric tables."""
import csv
from hashlib import file_digest
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parent
OUT=ROOT/"results"


def csvrows(p):
    with p.open(encoding="utf-8-sig",newline="") as f:return list(csv.DictReader(f))


def dig(p):
    with p.open("rb") as f:return file_digest(f,"sha256").hexdigest()


def main():
    r=json.loads((OUT/"complete.json").read_text())
    assert r["candidates_frozen_sha256"]==dig(ROOT/"admin/candidates_frozen.json")
    assert all(dig(OUT/f)==h for f,h in r["hashes"].items())
    attempts=csvrows(OUT/"逐次生成和检测.csv")
    groups=csvrows(OUT/"组别与重复汇总.csv")
    oracle=csvrows(OUT/"离线最优选图.csv")
    guides=csvrows(OUT/"Astra盲态提名核对.csv")
    fixed=csvrows(OUT/"全部固定候选.csv")
    assert len(attempts)==16 and len(groups)==4 and len(oracle)==12 and len(guides)==4
    for a in attempts:
        arm_frozen=[x for x in fixed if x["alias"]==a["alias"] and x["arm"]==a["effective_version"]]
        assert len(arm_frozen)==5
        accepted=[x for x in arm_frozen if x["called"]=="1"]
        assert len(accepted)==int(a["total_hit"])+int(a["fp"])
        assert int(a["target_hit"])==sum(x["matched"]==a["target"] for x in accepted)
    z=["四处转移灶的匿名四层 GPT Image 直接增强与 Astra 定量指导对照","",
       "四处来自此前四层常规剂量机制对照，输入只用同样范围的低剂量 DICOM 层。匿名四层 Astra 读片候选锁定后，在每个图堆按最高置信度及提名顺序选一个候选，围绕它计算原图灰度约束。无提名时指导组用直接提示另作随机生成。两个分支各两次。两次由相同输入和相同预算约束，未能配对随机种子。",
       "四层增强输出经固定配准与肝窗内残差回写入原体积。冻结 AtlasNet 对每份体积重新提取五个候选，阈值为 0.5754687786102295。病灶标注用于封存后的定位评分和离线选图。报告重点为目标命中、保留原始低剂量命中和减去原始低剂量后的未匹配报警数。新的未匹配位置另按层向 8 mm、三维 10 mm 进行一对一比较。",
       "", "两次生成的独立结果（整卷）", "分支｜重复｜通过质控｜命中目标｜原始命中丢失｜基线未匹配｜本组未匹配｜新未匹配位置"]
    for g in groups:
        z.append("｜".join(str(g[k]) for k in ("arm","draw","qc_pass","hits","lost","fp_raw","fp","fp_new_locations")))
    z+=["","逐灶候选池离线评分","目标｜Astra 有提名｜用于定量的提名命中｜直接池可找回｜指导池可找回｜合池可找回｜合池可找回且无丢失不增加误报"]
    for guide in sorted(guides,key=lambda x:x["target"]):
        subset={o["arm"]:o for o in oracle if o["alias"]==guide["alias"]}
        z.append("｜".join([guide["target"], guide["nominated"],guide["guided_used_target"],
                           *[subset[a]["target_recoverable"] for a in ("direct","guided","pooled")],
                           subset["pooled"]["target_recoverable_at_no_extra_fp_and_keep_raw"]]))
    z+=["","同一 L291 患者有三处，各自独立编辑和检测。离线最优选图只能说明这批已采样候选的潜力。择优使用标注，不能据此报告正常工作流的性能。候选按整套四层保留，未混合多份输出。"]
    report=OUT/"四处转移灶生成对照报告.txt"
    report.write_text("\n".join(z)+"\n")
    print(report)


if __name__=="__main__":
    main()

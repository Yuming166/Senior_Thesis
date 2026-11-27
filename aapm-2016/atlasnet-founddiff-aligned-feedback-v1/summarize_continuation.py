"""Collect verified endpoint and TCIA expansion results for the study record."""
import csv
import json
from pathlib import Path
from statistics import median

ROOT=Path(__file__).resolve().parent
TCIA=ROOT/"tcia"
CAP=ROOT/"cap/results"
TREATMENTS=("fidelity","aligned","limited")
CASE_NAMES=("L229","L175","L071")
DISPLAY=dict(fidelity="纯保真",aligned="对齐反馈",limited="对齐反馈且梯度限幅")


def table(path):
    with path.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def read(path):
    return json.loads(path.read_text())


def summarize():
    stats=read(TCIA/"results/临床扩容统计.json")
    splits=table(TCIA/"results/37例患者与临床标注.csv")
    assert stats["series_linkage"]=={"routine":116}
    assert sum(int(r["metastases"]) for r in splits)==54
    picked=read(TCIA/"admin/首批转移灶训练病例冻结.json")
    assert tuple(picked["cases"])==CASE_NAMES
    label_counts=[]
    geometry=[]
    for c in CASE_NAMES:
        lesions=table(TCIA/"results"/(c+"_截图定位核验.csv"))
        ct=read(TCIA/"data/pilot"/c/"pair_verified.json")
        assert ct["source_proxy"] is False and ct["maximum_matching_origin_delta_mm"]==0
        good=[r for r in lesions if r["matched"]=="True" and r["diagnosis"]=="Cancer (metastasis)"]
        assert len(good)==picked["metastases"][c]
        label_counts.append(len(good))
        geometry.append((c,ct["shape"][2],len(good)))
    assert sum(label_counts)==14
    sections=["TCIA 临床扩容与正式窗口反馈梯度对照","",
        "TCIA V8 腹部子包大小 59,556,680 字节。官方 Excel 与 361 张定位截图已通过 ZIP 完整性校验。",
        "排除已知重叠后有 37 位成对候选患者，29 位有临床标注，共 116 处。16 位含 54 处转移灶。所有记录的 SeriesUID 均匹配配对常规剂量。",
        "患者在查看任何方法效果之前按临床标注分层并冻结。无工作表记录的患者没有确认为阴性。",
        "分组｜患者数｜标注｜转移灶"]
    for kind in ("train","validation","test"):
        cases=[k for k in splits if k["split"]==kind]
        sections.append(f"{kind}｜{len(cases)}｜{sum(int(k['annotated_findings']) for k in cases)}｜{sum(int(k['metastases']) for k in cases)}")
    sections.extend(["","新下载训练患者｜对齐轴向切片数｜经截图与 DICOM 核验的转移灶"])
    sections.extend(f"{c}｜{n}｜{sites}" for c,n,sites in geometry)
    sections.extend(["","两个囊肿的已知位置梯度对照","共同初始化和 3 步保真预热。各分支再更新 9 步。限幅组把作用于图像的检测梯度范数限制到保真梯度范数的 1 倍。",
          "病例｜分支｜目标检出｜全例检出数｜未匹配报警｜局部 MAE (HU)｜反馈调用｜有效梯度｜中位步耗时 (秒)"])
    for case in ("L067","L143"):
        by_arm={r["arm"]:r for r in table(CAP/(case+"_整卷比较.csv"))}
        endpoints={r["arm"]:r for r in table(CAP/(case+"_保真与响应.csv")) if r["step"]=="9"}
        updates=table(CAP/(case+"_梯度更新.csv"))
        for arm in TREATMENTS:
            q=by_arm[arm]
            t=[r for r in updates if r["arm"]==arm]
            active=[x for x in t if x["active"]=="1"]
            assert len(t)==9 and not q["lost"]
            if arm=="limited":
                assert all(float(r["effective_ratio"])<=1.0000001 for r in t)
            sections.append(f"{case}｜{DISPLAY[arm]}｜{q['hit']}｜{q['count']}｜{q['unmatched']}｜{float(endpoints[arm]['core_hu_mae']):.2f}｜{0 if arm=='fidelity' else len(t)}｜{len(active)}｜{median(float(r['seconds']) for r in t):.2f}")
    contrast=table(CAP/"梯度对照_病灶背景HU.csv")
    sections.extend(["","标注中心与周围肝组织的关键层中位 HU 差，单位 HU","病例｜常规剂量｜纯保真｜对齐反馈｜限幅"])
    for case in ("L067","L143"):
        values={r["arm"]:float(r["center_minus_annulus_hu"]) for r in contrast if r["case"]==case}
        sections.append(case+"｜"+"｜".join(f"{values[a]:.1f}" for a in ("routine",*TREATMENTS)))
    sections.extend(["","真实转移灶机制筛查","整卷固定候选规则与 0.57547 阈值。对完整常规剂量独有检出的转移灶逐处执行三层同范围参考。只做训练病例的正例筛选。"])
    for case in CASE_NAMES:
        p=TCIA/"results"/(case+"_机制筛查.json")
        if not p.exists():
            sections.append(f"{case}  整卷读出尚未完成。")
            continue
        m=read(p)
        sections.append(f"{case}  FoundDiff={m['matched_f']}，完整常规剂量={m['matched_rd']}，特有检出转移灶={m['complete_routine_only_metastases']}")
        for q in sorted((TCIA/"results").glob(case+"_同范围转移灶结果*.json")):
            v=read(q)
            sections.append(f"对 {v['target']} 的三层同范围参考  检出={int(v['target_recovered'])}，保留原有检出={int(not v['lost'])}，未匹配报警={v['unmatched']}")
    output=ROOT/"tcia/results/研究进展_临床扩容与梯度对照.txt"
    output.write_text("\n".join(sections)+"\n")
    print(output)


if __name__=="__main__":
    summarize()

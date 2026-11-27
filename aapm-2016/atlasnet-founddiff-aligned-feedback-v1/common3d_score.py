"""Score all frozen image variants through the same 3D candidate readout."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np

from common3d_attribution import pick
from common3d_data import EXP, setup
from common3d_mayo import EVAL_ARMS, view_paths
from multi_eval import frontier, point
from shared_common import OUT, csv_rows, read, sha, write_rows
from shared_score import refs, spatial


NAMES={"low":"原始低剂量","founddiff":"FoundDiff","fidelity":"全肝等耗时纯保真","routine":"配对常规剂量"}
BUDGETS=(4,8,16)


def assess(plan):
    stats,local,events,curves=[],[],[],{}
    developed=plan["mayo_development"]
    ckpt=read(EXP/"weights/common.json")
    assert sha(EXP/"weights/common.pt")==ckpt["sha256"]
    assert not set(ckpt["mayo_train"])&set(developed+plan["mayo_locked"])
    assert all(not (EXP/"predictions"/c).exists() for c in plan["mayo_locked"])
    filenames={c:view_paths(c,True) for c in developed}
    for arm in EVAL_ARMS:
        pack={}
        for c in developed:
            f=filenames[c][arm]
            rec=read(EXP/"predictions"/c/(arm+".json"))
            assert rec["weights"]==ckpt["sha256"] and not rec["label_used_for_proposal"]
            assert rec["input_sha256"]==sha(f)
            ann,_=refs(c,nib.load(f))
            pack[c]=(rec["candidates"],ann)
        curve=list(frontier(pack))
        curves[arm]=curve
        write_rows(EXP/"results"/f"共同观察器FROC_{arm}.csv",curve)
        for total in BUDGETS:
            chosen=pick(curve,total)
            assigned=point(pack,chosen["threshold"])
            ids={l for hit,_,_ in assigned.values() for l in hit}
            assert len(ids)==chosen["metastases"] and sum(n for _,n,_ in assigned.values())==chosen["unmatched"]
            stats.append(dict(arm=arm,total_alarm_budget=total,allow_per_case=total/len(developed),
                  threshold=chosen["threshold"],metastases=len(ids),total_verified=10,
                  unmatched=chosen["unmatched"],hit="|".join(sorted(ids)),cases=len(assigned)))
            for c,(h,n,known) in assigned.items():
                local.append(dict(arm=arm,total_alarm_budget=total,case=c,threshold=chosen["threshold"],
                     unmatched=n,metastases="|".join(sorted(h)),known_findings="|".join(sorted(known))))
                p,g=pack[c]
                for gt in g:
                    if gt["diagnosis"]!="Cancer (metastasis)":
                        continue
                    l=gt["lesion"]
                    best=max((q for q in p if spatial.errors(q,gt)["eligible"]),key=lambda z:z["score"],default=None)
                    events.append(dict(arm=arm,total_alarm_budget=total,case=c,lesion=l,hit=int(l in h),unmatched=n,
                        threshold=chosen["threshold"],best_score=best["score"] if best else "",
                        best_rank=best["rank"] if best else ""))
    return stats,local,events,curves


def paired(local):
    rows=[]
    indexed={(r["arm"],r["total_alarm_budget"],r["case"]):r for r in local}
    for a,b in (("low","founddiff"),("low","fidelity"),("founddiff","fidelity"),("low","routine")):
        for total in BUDGETS:
            for c in setup()["mayo_development"]:
                q,w=indexed[a,total,c],indexed[b,total,c]
                old,new=(set(filter(None,z["metastases"].split("|"))) for z in (q,w))
                rows.append(dict(base=a,arm=b,budget=total,case=c,
                     acquired="|".join(sorted(new-old)),lost="|".join(sorted(old-new)),
                     retained="|".join(sorted(new&old)),alarms_before=q["unmatched"],alarms_after=w["unmatched"]))
    return rows


def plot(curves):
    fig,ax=plt.subplots(figsize=(6.7,4.1),constrained_layout=True)
    for a,lab,color in zip(EVAL_ARMS,("Raw low dose","FoundDiff","Full fidelity correction","Routine dose"),
                      ("#313c50","#267eb1","#ac4a20","#258064"),strict=True):
        track={}
        best=0.
        for r in sorted(curves[a],key=lambda x:(x["unmatched_per_case"],x["metastases"])):
            best=max(best,r["metastases"]/r["denominator"])
            track[r["unmatched_per_case"]]=best
        if max(track)<4:
            track[4.]=best
        ax.step(list(track),list(track.values()),where="post",label=lab,color=color,lw=2.)
    for x in (.5,1):
        ax.axvline(x,color="#bcbcbc",lw=.75,zorder=0)
    ax.spines[["top","right"]].set_visible(False)
    ax.set(xlim=(0,4),ylim=(0,1.02),xlabel="Unmatched alarms per patient",
           ylabel="Metastasis sensitivity",title="One adapted 3D reader across four frozen inputs")
    ax.grid(axis="y",color="#e6e6e6")
    ax.legend(frameon=False,loc="lower right",fontsize=8)
    fig.savefig(EXP/"results"/"共同3D观察器FROC.png",dpi=190)
    plt.close(fig)


def report(stats,changes):
    p=EXP/"results"
    raw=csv_rows(p/"CRLM逐灶结构统计.csv")
    selection=read(EXP/"admin/crlm_complete.json")
    count={k:len(v) for k,v in selection["valid"].items()}
    validation=csv_rows(p/"CRLM留出验证_预训练结构指标.csv")
    attributes=csv_rows(p/"真实灶候选与最小报警.csv")
    ratios=csv_rows(p/"公共候选离线分数替换.csv")
    current=read(EXP/"weights/common.json")
    lines=["# 冻结图像的共同三维观察器对照","",
           "继续使用既有八例 Mayo 开发患者与三位阳性患者的十处转移灶。封存测试仍未运行。未匹配报警包括可能缺少参考记录的候选。",
           "", "## 已有候选的收益归因", "",
           "| AtlasNet 候选 | FoundDiff 分数与最少报警 | 全肝纯保真分数与最少报警 |", "|---|---:|---:|"]
    for k in ("L160_1","L160_3"):
        rr=[next(z for z in attributes if z["lesion"]==k and z["observer"]=="atlas" and z["arm"]==a)
            for a in ("founddiff","multi_A_time")]
        lines.append(f"| {k} | "+" | ".join(f"{float(r['score']):.3f}／{r['minimum_attainable_unmatched']}" for r in rr)+" |")
    cover=next(x["candidates"] for x in ratios if x["observer"]=="atlas" and x["variant"]=="multi_A_time")
    alarms=csv_rows(p/"L160目标分数以上报警.csv")
    tally={}
    for a in ("founddiff","multi_A_time"):
        q=[r for r in alarms if r["arm"]==a and r["lesion"]=="L160_3"
           and r["observer"]=="atlas" and r["strictly_above"]=="1"]
        tally[a]="、".join(f"{c} {sum(r['case']==c for r in q)} 个" for c in sorted({r["case"] for r in q}))
    lines.extend(["",f"以 L160_3 自身的候选分数为截止点，FoundDiff 有 {tally['founddiff']} 排在它前面，"
                  f"全肝纯保真时为 {tally['multi_A_time']}。L221 与 L160 一起改变了八例共同工作点。",
                  f"离线分数替换限定为 {cover} 个可靠空间对应点，固定 FoundDiff 坐标，并保留已核验的其他发现分数。未能可靠对应、几何改变或候选分裂的记录另外输出。",
                  "", "| 分数替换 | AtlasNet 严格预算命中 | CLIP 严格预算命中 |", "|---|---:|---:|"])
    for tag,m,n in (("均用 FoundDiff","0","0"),("只换转移灶","1","0"),("只换未匹配候选","0","1"),("两类都换","1","1")):
        r=[next(x for x in ratios if x["observer"]==o and x["variant"]=="multi_A_time" and
                x["total_budget"]=="4" and x["metastasis_scores_from_variant"]==m and x["unmatched_scores_from_variant"]==n)
            for o in ("atlas","clip")]
        lines.append(f"| {tag} | "+" | ".join(f"{x['metastases']}/10（{x['attained_alarms']}）" for x in r)+" |")
    train=[x for x in raw if x["role"]=="train"]
    measured=[x for x in train if x["contrast_hu"]]
    with_vessel=[x for x in train if x["vessel_distance_mm"]]
    image=csv_rows(p/"CRLM病例成像参数.csv")
    thickness=[float(x["dicom_slice_thickness_mm"]) for x in image if x["role"]=="train" and x["dicom_slice_thickness_mm"]]
    rescored=p/"固定候选重评分工作点.csv"
    if rescored.is_file():
        r=csv_rows(rescored)
        model=read(EXP/"admin/rescore.json")
        n=[next(q for q in r if q["arm"]=="rescore" and q["budget"]==x) for x in ("4","8")]
        lines.extend(["",f"固定候选的重评分用 {model['true_metastases']} 个转移灶候选和 {model['verified_benign']} 个有明确非恶性诊断的候选拟合。"
            f"八例严格、较宽预算分别检出 {n[0]['metastases']}/10（{n[0]['actual_unmatched']} 报警）和 "
            f"{n[1]['metastases']}/10（{n[1]['actual_unmatched']} 报警）。未匹配候选未用作标签。"])
    lines.extend(["","## 共同观察器数据与训练","",
        f"CRLM 通过 CT—SEG 核验的训练、验证、封存患者分别为 {count['train']}、{count['validation']}、{count['locked_test']} 位。训练集有 {len(train)} 处三维分割灶，采用原发布分割，观察器从随机权重初始化。",
        f"训练病灶体积中位数 {np.median([float(x['volume_mm3']) for x in train]):.0f} mm³，"
        f"等效直径中位数 {np.median([float(x['equivalent_diameter_mm']) for x in train]):.1f} mm。"
        f"有可测肝背景的 {len(measured)} 处中，病灶与肝实质灰度差绝对值低于 10 HU 的有 {sum(abs(float(x['contrast_hu']))<10 for x in measured)} 处。"
        f"同时等效直径小于 10 mm 的有 {sum(abs(float(x['contrast_hu']))<10 and float(x['equivalent_diameter_mm'])<10 for x in measured)} 处。"
        f"有血管距离记录的 {len(with_vessel)} 处中，{sum(float(x['vessel_distance_mm'])<=3 for x in with_vessel)} 处距已有血管分割不超过 3 mm。",
        f"训练扫描 DICOM 层厚中位数 {np.median(thickness):.1f} mm，最小和最大值分别为 {min(thickness):.1f} 和 {max(thickness):.1f} mm。"
        f"共有 {len(thickness)} 例的层厚可读取。",
        f"CRLM 留出 {len(validation)} 位患者在适配前的预训练肿瘤、肝脏中位 Dice 为 "
        f"{np.median([float(r['tumor_dice']) for r in validation]):.3f}、{np.median([float(r['liver_dice']) for r in validation]):.3f}。",
        "初版结构训练在同一 CRLM 留出集的肿瘤中位 Dice 为 0.017。随后在选定的观察器上增加三维病灶中心监督并延长训练。"
        "结构调整依据 CRLM 检查完成，Mayo 开发组结果不参与这次改动。",
        f"Mayo 适配同时读取每个患者的原低剂量、FoundDiff 和折外纯保真，训练 {current['mayo_steps']} 步。诊断监督只来自核验的中心，CRLM 三维标注在适配阶段继续回放。"
        "冻结后用同一权重、同一位置提取和同一匹配读取前三种图像，以及配对常规剂量。",
        "", "## 同一观察器的整卷对照","",
        "括号为八例实际合计未匹配报警，工作点按开发集可达到的阈值扫描。","",
        "| 输入 | ≤0.5 个/例 | ≤1 个/例 | ≤2 个/例 |","|---|---:|---:|---:|"])
    for a in EVAL_ARMS:
        r=[next(x for x in stats if x["arm"]==a and x["total_alarm_budget"]==b) for b in BUDGETS]
        lines.append(f"| {NAMES[a]} | "+" | ".join(f"{x['metastases']}/10（{x['unmatched']}）" for x in r)+" |")
    lines.extend(["","### 逐灶得失",""])
    for a,b in (("low","founddiff"),("low","fidelity"),("founddiff","fidelity"),("low","routine")):
        for budget in BUDGETS[:2]:
            arr=[r for r in changes if (r["base"],r["arm"],r["budget"])==(a,b,budget)]
            def ids(k):
                return "、".join(sorted(v for r in arr for v in r[k].split("|") if v)) or "无"
            lines.append(f"- {NAMES[a]}到{NAMES[b]}，每例 {budget/8:g} 个报警预算，新增 {ids('acquired')}，丢失 {ids('lost')}。")
    previous_atlas=OUT/"selective/results/atlas_工作点.csv"
    old=csv_rows(previous_atlas)
    lines.extend(["","### 与冻结 AtlasNet 的同输入比较",""])
    for a,arm in (("founddiff","founddiff"),("fidelity","multi_A_time")):
        for budget in BUDGETS[:2]:
            then=next(r for r in old if r["arm"]==arm and float(r["budget"] if r["budget"]!="fixed" else -1)==budget/8)
            now=next(r for r in stats if r["arm"]==a and r["total_alarm_budget"]==budget)
            lines.append(f"- {NAMES[a]}，每例 {budget/8:g} 个报警预算，AtlasNet {then['metastases']}/10（{then['unmatched_total']}），共同观察器 {now['metastases']}/10（{now['unmatched']}）。")
    (p/"候选归因与共同观察器报告.md").write_text("\n".join(lines)+"\n")


def run():
    plan=setup()
    stats,local,events,curves=assess(plan)
    changes=paired(local)
    assert len(events)==120 and len(local)==96 and len(stats)==12
    for name,out in (("共同观察器_工作点",stats),("共同观察器_逐例",local),
                     ("共同观察器_逐灶",events),("共同观察器_配对得失",changes)):
        write_rows(EXP/"results"/(name+".csv"),out)
    plot(curves)
    report(stats,changes)


if __name__=="__main__":
    run()

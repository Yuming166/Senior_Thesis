"""Evaluate the frozen selector, full correction and FoundDiff on the same patients."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
import nibabel as nib
import numpy as np

from multi_eval import frontier, get_packs, point
from multi_spatial import footprint
from selective_folds import EXP, FOLDS, load_low, protocol
from shared_common import OUT, THRESHOLD, cohorts, read, sha, write_rows
from shared_score import refs, source, spatial


ARMS=("founddiff","multi_A_time","selective")
LABELS={"founddiff":"FoundDiff","multi_A_time":"全肝等耗时纯保真","selective":"选择性校正"}


def score_observer(name,arms):
    groups,_=get_packs(name,arms)
    assert tuple(groups)==arms
    stats=[]
    per_case=[]
    per_lesion=[]
    curves={}
    for arm,pack in groups.items():
        curve=list(frontier(pack))
        curves[arm]=curve
        write_rows(EXP/"results"/f"{name}_FROC_{arm}.csv",curve)
        selections=[]
        for limit in (.5,1.):
            p=max((r for r in curve if r["unmatched"]<=round(len(pack)*limit)),
                  key=lambda r:(r["metastases"],-r["unmatched"],r["threshold"]))
            selections.append((str(limit),p["threshold"]))
        selections.append(("fixed" if name=="atlas" else "default",
                  THRESHOLD if name=="atlas" else min(r["threshold"] for r in curve)))
        for level,cut in selections:
            assigned=point(pack,cut)
            hits={y for h,_,_ in assigned.values() for y in h}
            total=sum(s[1] for s in assigned.values())
            stats.append(dict(observer=name,arm=arm,budget=level,threshold=cut,cases=len(assigned),
                  metastases=len(hits),out_of=10,unmatched_total=total,unmatched_per_case=total/len(assigned),
                  detected="|".join(sorted(hits))))
            for case,(local,alarms,any_hits) in assigned.items():
                p,annotation=pack[case]
                per_case.append(dict(observer=name,arm=arm,budget=level,threshold=cut,case=case,
                         metastases="|".join(sorted(local)),known_findings="|".join(sorted(any_hits)),unmatched=alarms))
                for mark in annotation:
                    if mark["diagnosis"]!="Cancer (metastasis)":
                        continue
                    eligible=[c for c in p if spatial.errors(c,mark)["eligible"]]
                    best=max(eligible,key=lambda q:q["score"],default=None)
                    per_lesion.append(dict(observer=name,arm=arm,budget=level,case=case,lesion=mark["lesion"],
                        threshold=cut,hit=int(mark["lesion"] in local),unmatched=alarms,
                        best_eligible_score=best["score"] if best else "",best_eligible_rank=best.get("rank","") if best else ""))
    return stats,per_case,per_lesion,curves


def image_measure():
    per_case=[]
    per_lesion=[]
    for c in cohorts()["validation"]:
        _,fd,liver,im,ref=load_low(c,"validation",True)
        mask=EXP/"masks"/(c+".nii.gz")
        stamp=read(OUT/"inputs/selective"/(c+".json"))
        assert stamp["gate_sha256"]==sha(EXP/"admin/locked_gate.json")
        assert not stamp["routine_or_label_used_for_application"] and sha(mask)==stamp["alpha_sha256"]
        weights=nib.load(mask).get_fdata(dtype=np.float32)
        assert weights.shape==im.shape and weights.min()>=0 and weights.max()<=1
        paired=(liver[:,:,1:]&liver[:,:,:-1])
        labs,_=refs(c,im)
        mets=[x for x in labs if x["diagnosis"]=="Cancer (metastasis)"]
        spacing=im.header.get_zooms()[:3]
        for arm in ARMS:
            f,_=source(c,arm,"validation")
            i=nib.load(f)
            assert i.shape==im.shape and np.array_equal(i.affine,im.affine)
            arr=fd if arm=="founddiff" else i.get_fdata(dtype=np.float32)
            if arm=="selective":
                assert np.array_equal(arr[weights==0],fd[weights==0])
            x=arr-ref
            changed=arr-fd
            per_case.append(dict(case=c,arm=arm,liver_voxels=int(liver.sum()),hu_mae=float(np.abs(x[liver]).mean()),
               axial_difference_mae=float(np.abs(np.diff(x,axis=2)[paired]).mean()),
               changed_fraction=float(np.count_nonzero(changed[liver])/liver.sum()),
               avg_abs_hu_edit=float(np.abs(changed[liver]).mean()),
               selected_liver_fraction=stamp["selected_liver_fraction"] if arm=="selective" else ""))
            for q in mets:
                box,core=footprint(q,im.shape,spacing)
                px,py,z=(float(q["native_"+k]) for k in "xyz")
                sx,sy,_=spacing
                b=box
                radius=min(12.,q["radius"]*min(sx,sy))
                pad=[int(np.ceil((radius+6)/s)) for s in (sx,sy)]
                field=tuple(slice(max(0,round(p)-w),min(n,round(p)+w+1))
                            for p,w,n in zip((px,py),pad,im.shape[:2]))
                xx,yy=np.ogrid[field[0].start:field[0].stop,field[1].start:field[1].stop]
                dist=np.hypot((xx-px)*sx,(yy-py)*sy)
                central=np.asarray(liver[(*field,round(z))])
                near=(dist<=max(1.5,radius*.65)) & central
                ring=(dist>=radius+1.5)&(dist<=radius+6.)&central
                def contrast(v):
                    if not near.any() or not ring.any():
                        return ""
                    tile=v[(*field,round(z))]
                    return float(np.median(tile[near])-np.median(tile[ring]))
                a=contrast(arr)
                t=contrast(ref)
                per_lesion.append(dict(case=c,lesion=q["lesion"],arm=arm,roi_voxels=int(core.sum()),
                       hu_mae=float(np.abs(x[b][core]).mean()),avg_abs_hu_edit=float(np.abs(changed[b][core]).mean()),
                       key_slice_lesion_minus_ring_hu=a,routine_key_slice_lesion_minus_ring_hu=t,
                       contrast_error_hu=abs(a-t) if isinstance(a,float) and isinstance(t,float) else "",
                       gate_mean_weight=float(weights[b][core].mean()) if arm=="selective" else ""))
    assert len(per_case)==24 and len(per_lesion)==30
    return per_case,per_lesion


def charts(all_curves):
    fig,axes=plt.subplots(1,2,figsize=(9.3,4.25),sharey=True,constrained_layout=True)
    for ax,name,title in zip(axes,("atlas","clip"),("AtlasNet wide candidates","CLIP component ranking"),strict=True):
        for a,color,label in zip(ARMS,("#333333","#1d67a8","#b45024"),("FoundDiff","Full fidelity correction","Selective correction")):
            frontier_curve={}
            best=0
            for record in sorted(all_curves[name][a],key=lambda r:(r["unmatched_per_case"],r["metastases"])):
                best=max(best,record["metastases"])
                frontier_curve[record["unmatched_per_case"]]=best/10
            if max(frontier_curve)<2:
                frontier_curve[2.]=best/10
            ax.step(list(frontier_curve),list(frontier_curve.values()),where="post",color=color,label=label,lw=2.)
        for x in (.5,1):
            ax.axvline(x,color="#c5c5c5",lw=.8,zorder=0)
        ax.set(xlim=(0,2),ylim=(0,1.02),title=title,xlabel="Unmatched alarms per patient")
        ax.grid(axis="y",color="#e4e4e4")
        ax.spines[["top","right"]].set_visible(False)
    axes[0].set_ylabel("Metastasis sensitivity")
    axes[1].legend(frameon=False,loc="lower right",fontsize=8)
    fig.suptitle("Selective correction · 8 development patients, 10 verified metastases")
    fig.savefig(EXP/"results"/"选择性校正双观察器FROC.png",dpi=185)
    plt.close(fig)


def l160_preview():
    case="L160"
    ct=[nib.load(source(case,a,"validation")[0]) for a in ARMS]
    mask=nib.load(EXP/"masks"/(case+".nii.gz"))
    annotation,_=refs(case,ct[0])
    marks=[next(r for r in annotation if r["lesion"]==k) for k in ("L160_1","L160_3")]
    sx,sy=ct[0].header.get_zooms()[:2]
    fig,panels=plt.subplots(2,4,figsize=(9.0,5.2),constrained_layout=True)
    for row,ref in enumerate(marks):
        x,y,z=(float(ref["native_"+k]) for k in "xyz")
        hx,hy=round(22/sx),round(22/sy)
        xx=slice(round(x)-hx,round(x)+hx)
        yy=slice(round(y)-hy,round(y)+hy)
        extent=((xx.start-x-.5)*sx,(xx.stop-x-.5)*sx,(yy.start-y-.5)*sy,(yy.stop-y-.5)*sy)
        for col in range(4):
            ax=panels[row,col]
            image=ct[col] if col<3 else ct[0]
            tile=np.asarray(image.dataobj[xx,yy,round(z)]).T
            ax.imshow(tile,cmap="gray",origin="lower",vmin=-20,vmax=130,extent=extent,interpolation="nearest")
            if col==3:
                w=np.asarray(mask.dataobj[xx,yy,round(z)]).T
                overlay=ax.imshow(w,cmap="YlOrRd",origin="lower",vmin=0,vmax=1,extent=extent,
                                  interpolation="nearest",alpha=np.clip(w*.75,0,.75))
            ax.add_patch(Circle((0,0),ref["radius"]*min(sx,sy),color="#58eaff",lw=.85,fill=False,ls="--"))
            ax.set_axis_off()
            if row==0:
                ax.set_title(("FoundDiff","Full correction","Selective correction","Gate overlay")[col],fontsize=10)
            if col==0:
                ax.text(-.07,.5,ref["lesion"],transform=ax.transAxes,rotation=90,ha="center",va="center")
    fig.colorbar(overlay,ax=panels[:,3],shrink=.70,label="Edit weight")
    fig.suptitle("Native CT key slices · W/L 150/55 HU")
    fig.savefig(EXP/"results"/"L160选择区与原生切片.png",dpi=170)
    plt.close(fig)


def run():
    _,plan=protocol()
    rule=read(EXP/"admin/locked_gate.json")
    assert tuple(rule["training"])==tuple(sorted(plan["train"]))
    assert set(rule["training"]).isdisjoint(plan["development"]+plan["locked"])
    for f,pair in enumerate(FOLDS):
        observer=read(EXP/"checkpoints"/f"fold{f}.json")
        assert set(observer["excluded"])==set(pair) and set(observer["train"]).isdisjoint(pair)
    results=EXP/"results"
    curves={}
    comparisons={}
    image,lesions=image_measure()
    write_rows(results/"整肝HU与层间误差.csv",image)
    write_rows(results/"逐灶HU与选择权重.csv",lesions)
    for name in ("atlas","clip"):
        # Both score files and the unchanged binary component masks must be present.
        stats,cases,local,curve=score_observer(name,ARMS)
        assert len(stats)==9 and len(cases)==72 and len(local)==90
        write_rows(results/(name+"_工作点.csv"),stats)
        write_rows(results/(name+"_逐例报警.csv"),cases)
        write_rows(results/(name+"_逐灶命中.csv"),local)
        write_rows(results/(name+"_配对得失.csv"),pt_changes_for_observer(cases,name))
        curves[name]=curve
        comparisons[name]=(stats,local)
    charts(curves)
    l160_preview()
    report(rule,comparisons,image,lesions)


def pt_changes_for_observer(rows,name):
    groups=[r for r in rows if r["budget"] in ("0.5","1.0")]
    store={(x["arm"],x["budget"],x["case"]):x for x in groups}
    output=[]
    for bu in ("0.5","1.0"):
        for c in cohorts()["validation"]:
            for base,variant in (("founddiff","multi_A_time"),("founddiff","selective"),("multi_A_time","selective")):
                lhs,rhs=(store[a,bu,c] for a in (base,variant))
                previous,current=(set(filter(None,x["metastases"].split("|"))) for x in (lhs,rhs))
                output.append(dict(observer=name,budget=bu,case=c,base=base,variant=variant,
                     added="|".join(sorted(current-previous)),lost="|".join(sorted(previous-current)),
                     retained="|".join(sorted(previous&current)),unmatched_before=lhs["unmatched"],unmatched_after=rhs["unmatched"]))
    return output


def report(rule,comparisons,images,lesions):
    cal=rule["calibration_record"]
    decision=(f"每卷选择预测收益最高的 {cal['cutoff']:.0%} 区域格"
              if cal["policy"]=="rank_fraction" else f"预测 HU 收益阈值 {cal['cutoff']:.3f}")
    details=(f"冻结规则采用{decision}，训练折平均 HU MAE 改善 {cal['mean_gain_hu']:+.6f} HU，"
             f"实际平均覆盖肝区 {cal['mean_corrected_fraction']:.1%}。")
    if rule["exploratory_only"]:
        details+="没有门控配置达到 0.002 HU 的平均改善标准，本次保留少量区域的探索性读出。"
    draft=["# 选择性校正第一版","",
           "训练患者按病例分五折，每个等步数校正器只用其余 8 位训练患者，全部按相同的 22,660 步训练。选择器的训练标签为折外校正相对 FoundDiff 的局部配对 HU 改善。",
           "门控只读取原始低剂量五层的强度、噪声、面内结构和层间变化。自动肝掩膜限定处理区域。冻结后才对 8 例开发队列写回，同一全肝校正输出仅在所选区域内融合进 FoundDiff。",
           details,
           f"训练折若直接全肝校正，平均 HU MAE 改善为 {rule['crossover_full_mean_gain_hu']:+.3f} HU。",
           "选择性输出使用相同格式的全肝残差作为可用动作，以便直接比较回写范围对结果的影响。",
           "",
           "表中括号为 8 例实际合计未匹配报警。阈值在开发集上扫描，当前分母为 3 位阳性患者的 10 处转移灶。",
           "", "| 读出 | 方法 | ≤0.5 个/例 | ≤1 个/例 | L160 两处在低报警预算下的命中 |",
           "|---|---|---:|---:|---|"]
    for observer,(points,events) in comparisons.items():
        for arm in ARMS:
            h=[]
            target=[]
            for b in ("0.5","1.0"):
                r=next(q for q in points if q["arm"]==arm and q["budget"]==b)
                h.append(f"{r['metastases']}/10（{r['unmatched_total']}）")
                hit=[x["lesion"] for x in events if x["arm"]==arm and x["budget"]==b and x["hit"]
                     and x["lesion"] in ("L160_1","L160_3")]
                target.append("、".join(hit) or "无")
            draft.append(f"| {observer} | {LABELS[arm]} | {' | '.join(h)} | {'；'.join(target)} |")
    draft.extend(["","HU 指标使用配对常规剂量作为离线参考，按 8 例平均。","",
                  "| 方法 | 整肝 MAE（HU） | 层间差分 MAE（HU） | 发生编辑的肝区比例 |",
                  "|---|---:|---:|---:|"])
    for arm in ARMS:
        a=[r for r in images if r["arm"]==arm]
        draft.append(f"| {LABELS[arm]} | {np.mean([r['hu_mae'] for r in a]):.3f} | "
                     f"{np.mean([r['axial_difference_mae'] for r in a]):.3f} | "
                     f"{np.mean([r['changed_fraction'] for r in a]):.1%} |")
    draft.extend(["","L160 的逐灶 HU MAE 与门控覆盖","",
                  "| 病灶 | FoundDiff | 全肝 | 选择性 | 选择性权重 |",
                  "|---|---:|---:|---:|---:|"])
    for k in ("L160_1","L160_3"):
        p=[next(r for r in lesions if r["lesion"]==k and r["arm"]==a) for a in ARMS]
        draft.append(f"| {k} | "+" | ".join(f"{r['hu_mae']:.3f}" for r in p)+f" | {p[-1]['gate_mean_weight']:.1%} |")
    (EXP/"results"/"选择性校正实验报告.md").write_text("\n".join(draft)+"\n")


if __name__=="__main__":
    run()

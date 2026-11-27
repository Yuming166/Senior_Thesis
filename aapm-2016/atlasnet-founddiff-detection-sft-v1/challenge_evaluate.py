"""Score a frozen low-dose-only sample of the official AAPM challenge test set."""
from pathlib import Path
import nibabel as nib
import numpy as np
from study import ROOT, ORIGINAL, HELD_CASES, CHALLENGE, LD, THRESHOLD, arm_volume, digest, dump, read, save, table, local_module
from score import spatial, maximum, fp_difference

ARMS=("raw","founddiff","legacy","fidelity","detection_sft","domain_adapter")
RES=ROOT/"results"
TITLES={"raw":"原始低剂量","founddiff":"FoundDiff","legacy":"原校正器重训","fidelity":"仅保真校正",
        "detection_sft":"检测感知校正","domain_adapter":"固定图像、适配检测器"}


def image_path(case,arm):
    if arm=="raw":
        return LD/(case+".nii")
    return arm_volume(case,"founddiff" if arm=="domain_adapter" else arm)


def freeze():
    out={}
    file=ORIGINAL/"candidates/extract.py"
    assert digest(file)==read(ORIGINAL/"candidates/frozen.json")["files"]["extract.py"]
    extractor=local_module("fixed_candidate_extractor",file)
    regions=read(extractor.DATASET)["labels"]
    lock=read(ORIGINAL/"inference/settings.lock.json")
    for case in HELD_CASES:
        base=ROOT/"runs"/case/"atlas"
        geo=read(LD/(case+".json"))
        view={}
        for arm in ARMS:
            ct=image_path(case,arm)
            assert digest(ct)==read(ct.with_suffix(".json"))["sha256"]
            qc_path=base/arm/case/"complete.json"
            qc=read(qc_path)
            assert qc["source_sha256"]==digest(ct)
            assert qc["model_sha256"]["fold_all/checkpoint_final.pth"]==lock["checkpoint_sha256"]
            assert (qc["patch_size"],qc["tile_step_size"],qc["mirror_axes"])==(lock["patch_shape_zyx"],0.5,[0,1,2])
            if arm=="domain_adapter":
                assert qc["detector_domain_head_sha256"]==read(ROOT/"admin/training_complete.json")["checkpoints"][arm]
            im=nib.load(ct)
            fs=[base/arm/case/name for name in ("segmentation.nii.gz","liver_lesion_probability.nii.gz")]
            assert all(digest(p)==qc["outputs_sha256"][p.name] for p in fs)
            maps=[nib.load(p) for p in fs]
            assert all(v.shape==im.shape and np.allclose(v.affine,im.affine,atol=1e-4) for v in maps)
            selected,_=extractor.extract_arrays(case,*[np.asanyarray(v.dataobj).T for v in maps],im.affine,geo,regions,5)
            assert len(selected)==5
            rows=[dict(r,alias=case,case=case,candidate=r["candidate_id"],z_mm=float(r["slice_z_mm"])) for r in selected]
            view[arm]={"points":rows,"probability_path":str(fs[1]),"receipt_sha256":digest(qc_path)}
        out[case]=view
    dump(ROOT/"admin/candidates_frozen.json",out)
    return out


def main():
    assert CHALLENGE
    amendment=read(ROOT/"admin/selection_validation.json")
    assert tuple(amendment["scored_cases"])==HELD_CASES
    frozen=freeze()
    r=ROOT/"admin/reference.csv"
    assert digest(r)==read(ROOT/"admin/reference_sealed.json")["sha256"]
    refs=table(r)
    assert len(refs)==6 and all(x["diagnosis"].startswith("Metastasis") for x in refs)
    summary, candidates, lesions, independent=[],[],[],[]
    normal=read(ROOT/"admin/reference_sealed.json")["official_normal"]
    for case in HELD_CASES:
        truths=[x for x in refs if x["case"]==case]
        assert bool(truths)==(case not in normal)
        geo=read(LD/(case+".json"))
        sx,sy,_=nib.load(LD/(case+".nii")).header.get_zooms()
        appearances={}
        for arm,d in frozen[case].items():
            above=[x for x in d["points"] if float(x["score"])>=THRESHOLD]
            assignment=spatial.assignments(above,truths,[case])
            alarms=[a for a in above if a["candidate"] not in assignment]
            appearances[arm]=(set(assignment.values()),alarms,assignment)
        baseline, unmatched_base,_=appearances["founddiff"]
        for arm,d in frozen[case].items():
            hits,unmatched,assignment=appearances[arm]
            new,ceased=fp_difference(unmatched_base,unmatched,{"sx":sx,"sy":sy})
            summary.append(dict(case=case,arm=arm,hits=len(hits),reference_count=len(truths),unmatched=len(unmatched),
                                new_alarm_locations_vs_founddiff=new,ceased_alarm_locations_vs_founddiff=ceased,
                                new_lesions="|".join(sorted(hits-baseline)),lost_lesions="|".join(sorted(baseline-hits)),
                                detected_lesions="|".join(sorted(hits))))
            for p in d["points"]:
                candidates.append(dict(case=case,arm=arm,rank=p["rank"],score=p["score"],thresholded=int(float(p["score"])>=THRESHOLD),
                    matched=assignment.get(p["candidate"],""),x=p["x"],y=p["y"],z_mm=p["z_mm"],instance=p["dicom_instance"]))
            for rr in truths:
                lesions.append(dict(case=case,arm=arm,lesion=rr["lesion"],diagnosis=rr["diagnosis"],
                                    hit=int(rr["lesion"] in hits),atlas_local_max=maximum(Path(d["probability_path"]),geo,rr)))
        aux=read(ROOT/"runs"/case/"independent/candidates_frozen.json")
        for arm,d in aux.items():
            assert d["input_sha256"]==digest(image_path(case,arm))
            assignment=spatial.assignments(d["candidates"],truths,[case])
            independent.append(dict(case=case,arm=arm,hits=len(assignment),unmatched=len(d["candidates"])-len(assignment),
                              detected_lesions="|".join(sorted(assignment.values()))))
    for file,rows in (("官方测试逐患者.csv",summary),("官方测试逐病灶.csv",lesions),
                      ("官方测试AtlasNet候选.csv",candidates),("官方测试独立模型.csv",independent)):
        save(RES/file,rows)
    assert len(candidates)==90 and len(lesions)==36 and len(independent)==15
    lines=["官方 AAPM 测试病例整卷检出对照","",
           "使用官方测试集的 L205、L554、L581。L205 和 L581 有 6 个确认转移灶，L554 的官方分类为 Normal。三例均排除了官方与 Mayo 2020 的已知重叠，FoundDiff 逐例预训练名单无法核实。L562 的标注截图没有通过几何核验，在看整卷评分前换为下一位符合条件的病例 L581。",
           "两剂量对照的保真度仍使用开发留出集。本测试归档仅有四分之一剂量。官方截图和低剂量图在患者内对齐，圆标注换算到原生坐标，多边形标注用面积等效半径。相对确认标签未匹配的候选计为报警。L581 另有一处没有定位截图的不确定项，未计入确认病灶。",
           f"AtlasNet 整卷阈值 {THRESHOLD:.5f} 与开发对照相同。FoundDiff 和所有适配权重均固定。", "",
           "方法｜AtlasNet 转移灶检出/6｜未匹配报警｜正常例报警｜相对 FoundDiff 新增病灶｜相对 FoundDiff 丢失病灶"]
    for arm in ARMS:
        q=[x for x in summary if x["arm"]==arm]
        lines.append(f"{TITLES[arm]}｜{sum(x['hits'] for x in q)}｜{sum(x['unmatched'] for x in q)}｜{sum(x['unmatched'] for x in q if x['case'] in normal)}｜"+
                     ("|".join(x["new_lesions"] for x in q if x["new_lesions"]) or "—")+"｜"+
                     ("|".join(x["lost_lesions"] for x in q if x["lost_lesions"]) or "—"))
    lines+=["","独立冻结 CLIP-Driven Universal Model","方法｜转移灶检出/6｜未匹配报警｜正常例报警"]
    for arm in ARMS[:-1]:
        q=[x for x in independent if x["arm"]==arm]
        lines.append(f"{TITLES[arm]}｜{sum(x['hits'] for x in q)}｜{sum(x['unmatched'] for x in q)}｜{sum(x['unmatched'] for x in q if x['case'] in normal)}")
    (RES/"官方测试对照报告.txt").write_text("\n".join(lines)+"\n")
    print(*lines,sep="\n",flush=True)
    dump(RES/"complete.json",{"files":{p.name:digest(p) for p in RES.iterdir() if p.suffix in (".csv",".txt")},
                              "references_sha256":digest(r),"candidates_sha256":digest(ROOT/"admin/candidates_frozen.json")})


if __name__=="__main__":
    main()

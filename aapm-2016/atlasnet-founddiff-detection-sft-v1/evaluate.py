"""Freeze whole-volume candidates and compare detection and paired anatomy."""
from collections import defaultdict
from pathlib import Path
import time

import nibabel as nib
import numpy as np

from study import (ROOT, BASE, ORIGINAL, LD, RD, LIVER, MECHANISM, TRAIN_CASES, HELD_CASES, ALL_ARMS as ARMS,
                   THRESHOLD, arm_volume, digest, dump, read, save, table, local_module)
from score import maximum, old, spatial, fp_difference

RES=ROOT/"results"
FULL=BASE/"atlasnet-full-dose-v1"
METASTASIS="Cancer (metastasis)"


def input_image(case,arm):
    if arm=="raw":
        return LD/(case+".nii")
    if arm=="routine":
        return RD/(case+".nii")
    return arm_volume(case,"founddiff" if arm=="domain_adapter" else arm)


def locked_probability(case,arm,path):
    folder=(ORIGINAL/"inference"/case if arm=="raw" else
            FULL/"inference"/case if arm=="routine" else ROOT/"runs"/case/"atlas"/arm/case)
    qc=read(folder/"complete.json")
    lock=read(ORIGINAL/"inference/settings.lock.json")
    archived=read(ORIGINAL/"inference"/case/"complete.json")
    assert qc["model_sha256"]==archived["model_sha256"]
    assert qc["model_sha256"]["fold_all/checkpoint_final.pth"]==lock["checkpoint_sha256"]
    checks=("patch_size","configuration","mirror_axes","gaussian","tile_step_size","logit_dtype","cuda_autocast","versions")
    assert all(qc[key]==archived[key] for key in checks)
    assert qc["source_sha256"]==digest(path)
    prob=folder/"liver_lesion_probability.nii.gz"
    seg=folder/"segmentation.nii.gz"
    for artifact in (prob,seg):
        assert digest(artifact)==qc["outputs_sha256"][artifact.name]
    if arm=="domain_adapter":
        assert qc["detector_domain_head_sha256"]==read(ROOT/"admin/training_complete.json")["checkpoints"][arm]
        assert qc["changed_logit_channel"]==17
    return folder,seg,prob


def freeze():
    extractor=local_module("unchanged_atlas_candidate_extractor",ORIGINAL/"candidates/extract.py")
    assert digest(ORIGINAL/"candidates/extract.py")==read(ORIGINAL/"candidates/frozen.json")["files"]["extract.py"]
    regions=read(extractor.DATASET)["labels"]
    records={}
    for case in HELD_CASES:
        geo=read(LD/(case+".json"))
        old.PID=case
        records[case]={}
        for arm in ARMS:
            path=input_image(case,arm)
            if arm not in ("raw","routine"):
                assert digest(path)==read(path.with_suffix(".json"))["sha256"]
            folder,seg,prob=locked_probability(case,arm,path)
            if arm in ("raw","routine"):
                rows=old.checked_archive(arm)
            else:
                native=nib.load(path)
                maps=[nib.load(p) for p in (seg,prob)]
                assert all(m.shape==native.shape and np.allclose(m.affine,native.affine,atol=1e-4) for m in maps)
                rows,_=extractor.extract_arrays(case,*[np.asanyarray(m.dataobj).T for m in maps],native.affine,geo,regions,5)
            assert len(rows)==5
            cands=[dict(r,case=case,alias=case,candidate=r["candidate_id"],z_mm=float(r["slice_z_mm"])) for r in rows]
            records[case][arm]={"points":cands,"prob":str(prob),"input":str(path),
                  "inference_receipt":digest(folder/"complete.json")}
    dump(ROOT/"admin/atlas_candidates_frozen.json",records)
    return records


def score(records,refs):
    rows, matches, candidates=[],[],[]
    for case, arms in records.items():
        geo=read(LD/(case+".json"))
        these=[dict(r,alias=case) for r in refs if r["case"]==case]
        outputs={}
        for arm,d in arms.items():
            cs=d["points"]
            above=[c for c in cs if float(c["score"])>=THRESHOLD]
            found=spatial.assignments(above,these,[case])
            unmatched=[c for c in above if c["candidate"] not in found]
            outputs[arm]=(set(found.values()),unmatched,found)
        raw, raw_fp, _=outputs["raw"]
        fd, fd_fp, _=outputs["founddiff"]
        for arm,d in arms.items():
            hits,unmatched,found=outputs[arm]
            new_raw,ceased_raw=fp_difference(raw_fp,unmatched,these[0])
            new_fd,ceased_fd=fp_difference(fd_fp,unmatched,these[0])
            rows.append(dict(case=case,arm=arm,references=len(these),hit=len(hits),unmatched=len(unmatched),
                  new_from_founddiff="|".join(sorted(hits-fd)),loss_from_founddiff="|".join(sorted(fd-hits)),
                  new_from_raw="|".join(sorted(hits-raw)),loss_from_raw="|".join(sorted(raw-hits)),
                  new_alarm_locations_vs_fd=new_fd,ceased_alarm_locations_vs_fd=ceased_fd,
                  new_alarm_locations_vs_raw=new_raw,ceased_alarm_locations_vs_raw=ceased_raw))
            for point in d["points"]:
                candidates.append(dict(case=case,arm=arm,rank=point["rank"],candidate=point["candidate_id"],
                       instance=point["dicom_instance"],x=point["x"],y=point["y"],z_mm=point["slice_z_mm"],
                       score=point["score"],called=int(float(point["score"])>=THRESHOLD),
                       lesion=found.get(point["candidate_id"],"")))
            for ref in these:
                key=ref["lesion"]
                match=next((c for c,k in found.items() if k==key),"")
                prob=Path(d["prob"])
                matches.append(dict(case=case,lesion=key,diagnosis=ref["diagnosis"],arm=arm,
                      hit=int(key in hits),candidate=match,atlas_local_max=maximum(prob,geo,ref)))
    return rows,matches,candidates


def score_independent(refs):
    result=[]
    for case in HELD_CASES:
        contained=[dict(r,alias=case) for r in refs if r["case"]==case]
        sealed=read(ROOT/"runs"/case/"independent/candidates_frozen.json")
        for arm,d in sealed.items():
            assert d["input_sha256"]==digest(input_image(case,arm))
            found=spatial.assignments(d["candidates"],contained,[case])
            labels=set(found.values())
            result.append(dict(case=case,arm=arm,hits=len(labels),
                 metastasis=sum(r["diagnosis"]==METASTASIS and r["lesion"] in labels for r in contained),
                 unmatched=len(d["candidates"])-len(found),lesions="|".join(sorted(labels))))
    return result


def fidelity(refs):
    whole,roi=[],[]
    images=("raw","founddiff","legacy","fidelity","detection_sft")
    for case in HELD_CASES:
        affine=nib.load(RD/(case+".nii")).affine
        liver_img=nib.load(LIVER/(case+".nii.gz"))
        assert np.allclose(affine,liver_img.affine,atol=1e-4,rtol=0)
        liver=np.asanyarray(liver_img.dataobj)>0
        routine=nib.load(RD/(case+".nii"))
        geo=read(LD/(case+".json"))
        for arm in images:
            path=input_image(case,arm)
            source=nib.load(path)
            assert source.shape==routine.shape==liver.shape and np.array_equal(source.affine,routine.affine)
            # Read only same liver voxels. Geometry stays in native CT units.
            errors=[]
            planes=liver.sum(axis=(0,1))>0
            for z in np.flatnonzero(planes):
                mask=liver[:,:,z]
                p=np.asarray(source.dataobj[:,:,z],dtype=np.float32)
                t=np.asarray(routine.dataobj[:,:,z],dtype=np.float32)
                errors.append(np.abs(p[mask]-t[mask]))
            whole.append(dict(case=case,arm=arm,liver_mean_absolute_hu_error=float(np.mean(np.concatenate(errors))),
                              liver_voxels=int(liver.sum())))
            for r in [r for r in refs if r["case"]==case]:
                x,y,sx,sy,rad=[float(r[k]) for k in ("x","y","sx","sy","radius")]
                z=int(np.argmin(np.abs(np.asarray(geo["z_mm"])-float(r["z_mm"]))))
                half=max(8,int(np.ceil(1.7*rad)))
                a,b=round(x),round(y)
                xx,yy=np.ogrid[a-half:a+half+1,b-half:b+half+1]
                pixel_distance=np.hypot(xx-x,yy-y)
                disk=pixel_distance<=rad
                box=(slice(a-half,a+half+1),slice(b-half,b+half+1),slice(z-2,z+3))
                pred=np.asarray(source.dataobj[box],dtype=np.float32)
                target=np.asarray(routine.dataobj[box],dtype=np.float32)
                display=pred-target
                x_error=np.abs(np.diff(display,axis=0))[disk[1:]&disk[:-1]]
                y_error=np.abs(np.diff(display,axis=1))[disk[:,1:]&disk[:,:-1]]
                z_error=np.abs(np.diff(display,axis=2))[disk]
                z_focus=(rad<pixel_distance)&(pixel_distance<=1.7*rad)&liver[box][:,:,2]
                get_gap=lambda p:float(np.median(p[:,:,2][z_focus])-np.median(p[:,:,2][disk]))
                roi.append(dict(case=case,lesion=r["lesion"],diagnosis=r["diagnosis"],arm=arm,
                    lesion_roi_hu_mae=float(np.abs(display)[disk].mean()),
                    in_plane_difference_mae_hu=float(np.concatenate([x_error.ravel(),y_error.ravel()]).mean()),
                    axial_difference_mae_hu=float(z_error.mean()),
                    key_plane_hu_gap=get_gap(pred) if z_focus.any() else "",
                    routine_key_plane_hu_gap=get_gap(target) if z_focus.any() else ""))
    return whole,roi


def summary(case_rows, lesions, independent, whole, details):
    labels={"raw":"原始低剂量","founddiff":"FoundDiff","legacy":"原校正器按相同训练集重训","fidelity":"配对 HU、边缘和跨层保真校正",
            "detection_sft":"加入冻结 AtlasNet 连续反馈","domain_adapter":"固定 FoundDiff，只适配检测器",
            "routine":"常规剂量"}
    lines=["FoundDiff 任务感知监督与检测器域适配对照","",
           "训练 6 位 AAPM 患者，留出 L096 和 L192 作开发验证。L291 和 L506 整体排除。留出病例来自既有 AAPM 数据，未作外部确认。",
           "FoundDiff 处理全卷。两版校正器用同一网络、相同初始化和样本顺序，训练 360 步。两者都以配对 HU、面内差分和层间差分为目标。检测感知版增加冻结 AtlasNet 的局部连续反馈，同时约束负样本响应。训练观察器使用 32×64×64 小块；正式 AtlasNet 读出使用原整卷流程与原阈值。",
           "原校正器另按上轮 HU 与层间误差的训练方案重训 500 步，使用相同的六名训练患者。",
           "检测器域适配固定 FoundDiff 图像，并只学习把 AtlasNet 的 18 个连续通道映射到肝病灶通道的残差。所有图像增强在留出集使用原始低剂量与固定肝区，不读取病灶坐标或常规剂量 CT。常规剂量和标注在离线评估使用。",
           "", "模型｜检出/10｜转移灶检出/8｜未匹配报警｜相对 FoundDiff 新检出｜相对 FoundDiff 丢失"]
    for arm in ARMS:
        case=[x for x in case_rows if x["arm"]==arm]
        met=sum(x["hit"] for x in lesions if x["arm"]==arm and x["diagnosis"]==METASTASIS)
        additions="|".join(x["new_from_founddiff"] for x in case if x["new_from_founddiff"]) or "—"
        removals="|".join(x["loss_from_founddiff"] for x in case if x["loss_from_founddiff"]) or "—"
        lines.append(f"{labels[arm]}｜{sum(x['hit'] for x in case)}｜{met}｜{sum(x['unmatched'] for x in case)}｜{additions}｜{removals}")
    lines+=["", "独立冻结 CLIP-Driven Universal Model", "方法｜检出/10｜转移灶检出/8｜未匹配报警"]
    for arm in ("raw","founddiff","legacy","fidelity","detection_sft","routine"):
        rows=[r for r in independent if r["arm"]==arm]
        lines.append(f"{labels[arm]}｜{sum(x['hits'] for x in rows)}｜{sum(x['metastasis'] for x in rows)}｜{sum(x['unmatched'] for x in rows)}")
    lines+=["","与常规剂量的配对误差，单位 HU",
            "方法｜两例肝内 MAE 平均｜病灶定位 ROI MAE 平均｜面内差分 MAE｜层间差分 MAE"]
    for arm in ("raw","founddiff","legacy","fidelity","detection_sft"):
        tissue=[x["liver_mean_absolute_hu_error"] for x in whole if x["arm"]==arm]
        r=[x for x in details if x["arm"]==arm]
        q=[float(np.mean(tissue))]+[float(np.mean([x[k] for x in r])) for k in
                       ("lesion_roi_hu_mae","in_plane_difference_mae_hu","axial_difference_mae_hu")]
        lines.append(labels[arm]+"｜"+"｜".join(f"{v:.3f}" for v in q))
    lines+=["","病灶 ROI 由官方定位圆与邻层定义，形态指标是差分误差。未匹配报警与现有标注比较。此前对 AAPM 训练归档的这 10 位患者均有过数据或结果查阅，FoundDiff 预训练病例范围也无法逐例核实。"]
    report=RES/"检测反馈与域适配报告.txt"
    report.write_text("\n".join(lines)+"\n")
    print(*lines,sep="\n",flush=True)


def main():
    for case in HELD_CASES:
        native=ROOT/"runs"/case/"atlas/legacy"/case/"complete.json"
        other=ROOT/"runs"/case/"independent/candidates_frozen.json"
        while not native.is_file() or not other.is_file() or "legacy" not in read(other):
            time.sleep(4)
    records=freeze()
    refs=[r for r in table(BASE/"blind-astra-v1/results/reference.csv") if r["case"] in HELD_CASES]
    assert len(refs)==10 and sum(r["diagnosis"]==METASTASIS for r in refs)==8
    case_rows,matches,candidates=score(records,refs)
    aux=score_independent(refs)
    whole,details=fidelity(refs)
    assert len(candidates)==70 and len(matches)==70 and len(case_rows)==14
    for name,rows in (("按患者整卷对照.csv",case_rows),("逐灶对照.csv",matches),("AtlasNet候选与报警.csv",candidates),
                      ("独立冻结检测器.csv",aux),("整肝HU误差.csv",whole),("病灶HU与形态指标.csv",details)):
        save(RES/name,rows)
    summary(case_rows,matches,aux,whole,details)
    dump(RES/"complete.json",{"threshold":THRESHOLD,"files":{p.name:digest(p) for p in RES.iterdir() if p.suffix in (".csv",".txt")}})


if __name__=="__main__":
    main()

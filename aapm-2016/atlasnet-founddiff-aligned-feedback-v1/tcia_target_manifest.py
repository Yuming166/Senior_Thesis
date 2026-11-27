"""Publish exact supervision eligibility and input provenance for the screened TCIA sites."""
import csv
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parent
STUDY=ROOT/"tcia"
DATA=STUDY/"data/pilot"
CASES=("L229","L175","L071")


def read(path):
    return json.loads(path.read_text())


def table(path):
    with path.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def write(path,data):
    path.write_text(json.dumps(data,ensure_ascii=False,indent=2)+"\n")


def manifest():
    summary=[]
    training=[]
    lock=read(STUDY/"admin/患者划分冻结.json")["assignment"]
    for case in CASES:
        assert lock[case]["split"]=="train"
        source=DATA/case
        results=STUDY/"results"
        scan=read(results/(case+"_机制筛查.json"))
        sites=table(results/(case+"_截图定位核验.csv"))
        f,rd=set(scan["matched_f"]),set(scan["matched_rd"])
        overrides=[read(p) for p in sorted(results.glob(case+"_同范围转移灶结果*.json"))]
        evaluated={r["target"]:r for r in overrides}
        assert set(evaluated)==set(scan["complete_routine_only_metastases"])
        for site in sites:
            if site["diagnosis"]!="Cancer (metastasis)":
                continue
            assert site["matched"]=="True"
            lesion=site["lesion"]
            support=None
            local=evaluated.get(lesion)
            if lesion in f:
                label="already_visible_protection"
            elif lesion not in rd:
                label="detector_misses_on_routine"
            elif not local or lesion!=local["target"]:
                label="routine_only_pending_scope_test"
            elif not local["target_recovered"]:
                label="scope_reference_not_recovered"
            else:
                label="qualified_local_recovery_positive"
                reference_name=local.get("arm","scope")
                control=read(source/(reference_name+".json"))
                support=control["support_xyz"]
                assert support==local["scope"]
                assert sha(source/(reference_name+".nii"))==control["sha256"]
                assert sha(source/"founddiff.nii")==control["input_f_sha256"]
                assert sha(source/"routine.nii")==control["input_routine_sha256"]
                card=dict(case=case,lesion=lesion,split="train",source_low=str(source/"low.nii"),
                          background=str(source/"founddiff.nii"),scoped_teacher=str(source/(reference_name+".nii")),
                          full_reference=str(source/"routine.nii"),native_center_xyz=[
                              float(site["native_x"]),float(site["native_y"]),int(site["native_z"])],
                          native_routine_dicom_instance=int(site["dicom_instance"]),
                          native_z_mm=float(site["z_mm"]),clinical_radius_pixels=float(site["workbook_radius"]),
                          support_xyz=support,detector_operating_threshold=.5754687786102295,
                          known_location_reference_check_only=True,
                          old_hits_preserved=not local["lost"],
                          hashes={n:sha(source/n) for n in ("low.nii","founddiff.nii",reference_name+".nii","routine.nii")})
                training.append(card)
            summary.append(dict(case=case,lesion=lesion,split="train",role=label,original_founddiff_hit=int(lesion in f),
                                full_routine_hit=int(lesion in rd),local_reference_tested=int(local is not None and local["target"]==lesion),
                                local_reference_recovered=int(bool(local and local["target"]==lesion and local["target_recovered"])),
                                support_xyz=json.dumps(support) if support else ""))
    assert len(summary)==14
    path=STUDY/"results"/"真实转移灶机制分层.csv"
    with path.open("w",newline="",encoding="utf-8-sig") as f:
        out=csv.DictWriter(f,fieldnames=summary[0].keys())
        out.writeheader()
        out.writerows(summary)
    write(STUDY/"admin"/"真实转移灶恢复训练样本.json",training)
    print(path)
    print([(x["case"],x["lesion"]) for x in training])


if __name__=="__main__":
    manifest()

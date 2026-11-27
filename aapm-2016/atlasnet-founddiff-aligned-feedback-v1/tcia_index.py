"""Link the public TCIA lesion table with the paired Siemens metadata, then freeze patient assignments."""
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import re
import sys
from zipfile import ZipFile

from official_roi import ORIGINAL, ROOT

STUDY=ROOT/"tcia"
sys.path.insert(0,str(ROOT/"cap/python-deps"))
from openpyxl import load_workbook

BOOK=ROOT/"inputs/TCIA_Abdomen_Clinical.xlsx"
ARCHIVE=ROOT/"inputs/TCIA_Abdomen_Clinical_v4_20260721.zip"
PREVIOUS=ORIGINAL/"data-expansion"
SPLIT_SEED=221107
TRUTH=("Histology","Resection_or_Biopsy","Similar_Proven_Lesion","Progression",
       "Response_to_Therapy","Stable_>6m","Review_by_2nd_ Rad")


def checksum(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def csv_file(path,rows):
    assert rows
    with path.open("w",newline="",encoding="utf-8-sig") as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def load():
    manifest=json.loads((ROOT/"admin/TCIA腹部子包下载核验.json").read_text())
    assert checksum(ARCHIVE)==manifest["sha256"]
    with ZipFile(ARCHIVE) as archive:
        assert archive.read(manifest["clinical_workbooks"][0])==BOOK.read_bytes()
        images={Path(n).name.casefold():n for n in archive.namelist() if Path(n).suffix.lower() in (".jpg",".jpeg",".png")}
    assert len(images)==manifest["screenshot_count"]
    with (PREVIOUS/"成对腹部图像候选.csv").open(encoding="utf-8-sig") as f:
        all_pairs={r["case"]:r for r in csv.DictReader(f)}
    preview=json.loads((PREVIOUS/"下载与配对核验.json").read_text())
    downloaded={r["case"] for r in preview["verified"]}
    raw=load_workbook(BOOK,read_only=True,data_only=True)
    keys={(r[0],int(r[1])):r[2] for r in list(raw["KEY"].values)[1:] if isinstance(r[1],(int,float))}
    assert "metas" in keys["Diagnosis",200].lower() and "cyst" in keys["Diagnosis",201].lower()
    rows=iter(raw["Abdomen"].values)
    next(rows)
    head=next(rows)
    regions=[]
    for input_cells in rows:
        row=dict(zip(head,input_cells,strict=True))
        case=str(row["Case"])
        assert re.fullmatch(r"L\d{3}",case)
        lesion_id=str(row["Lesion ID"])
        location=str(row["Location_(Pixel Coordinates)"])
        roi=re.fullmatch(r"R\s+(\S+)\s+C\s+(\S+)\s+(\S+)\s+(\S+)",location)
        coords=roi.groups() if roi else ("","","","")
        snapshot=str(row["Snapshot_Filename"])
        series=str(row["SeriesUID"])
        category=int(row["Diagnosis"])
        pair=all_pairs.get(case)
        reference_uid_status=("routine" if series==pair["routine_series"] else "low" if series==pair["low_series"] else "unmatched") if pair else "no_siemens_pair"
        source={k:str(row[k]) for k in TRUTH if row[k] not in (None,"","NULL")}
        regions.append(dict(case=case,manufacturer=row["Manufacturer"],lesion=case+"_"+lesion_id,
                            official_lesion_id=lesion_id,diagnosis_code=category,diagnosis=keys["Diagnosis",category],
                            description=row["Complete_Diagnosis"],clinical_series_uid=series,
                            paired_series_relation=reference_uid_status,
                            location_original=location,excel_radius=coords[0],excel_x=coords[1],excel_y=coords[2],excel_z=coords[3],
                            screenshot=snapshot,screenshot_member=images.get(snapshot.casefold(),""),
                            source_of_truth=json.dumps(source,ensure_ascii=False,sort_keys=True),
                            known_2016_overlap=pair["known_aapm_test_overlap"] if pair else "",
                            eligible_pair=int(bool(pair) and int(pair["eligible_for_pair_qc"])==1)))
    assert len(regions)==361 and len({r["lesion"] for r in regions})==361
    assert all(r["screenshot_member"] for r in regions)
    eligible={p for p,a in all_pairs.items() if a["eligible_for_pair_qc"]=="1"}
    assert len(eligible)==37
    joined=[r for r in regions if r["case"] in eligible]
    by_case=defaultdict(list)
    for lesion in joined:
        by_case[lesion["case"]].append(lesion)
    original=[r for r in regions if r["manufacturer"]=="Siemens"]
    assert len(original)==143 and len({r["case"] for r in original})==40
    assert len([r for r in original if r["diagnosis_code"]==200])==77
    strata=defaultdict(list)
    for case in sorted(eligible):
        p=by_case[case]
        group="metastatic" if any(r["diagnosis_code"]==200 for r in p) else "other_annotated" if p else "no_row_in_workbook"
        strata[group].append(case)
    assigned={}
    for group,cases in strata.items():
        sequence=sorted(cases,key=lambda c:hashlib.sha256(f"{SPLIT_SEED}:{group}:{c}".encode()).hexdigest())
        mark_dev=max(1,round(len(sequence)*0.2))
        mark_test=max(1,round(len(sequence)*0.2))
        for i,case in enumerate(sequence):
            phase="validation" if i<mark_dev else "test" if i<mark_dev+mark_test else "train"
            assigned[case]=(phase,group)
    store=[]
    for c,(phase,group) in sorted(assigned.items()):
        ls=by_case[c]
        a=all_pairs[c]
        store.append(dict(case=c,clinical_stratum=group,split=phase,
                          annotated_findings=len(ls),metastases=sum(r["diagnosis_code"]==200 for r in ls),
                          cysts=sum(r["diagnosis_code"]==201 for r in ls),
                          routine_uid_matched=sum(r["paired_series_relation"]=="routine" for r in ls),
                          pair_downloaded=int(c in downloaded),routine_series=a["routine_series"],low_series=a["low_series"],
                          known_normal_confirmation="none_in_sheet" if not ls else "annotated_positive_case"))
    lock=dict(seed=SPLIT_SEED,
              methodology="Fixed patient allocation stratified by clinical report metadata only. No model outputs were consulted.",
              workbook_sha256=checksum(BOOK),candidate_metadata_sha256=checksum(PREVIOUS/"成对腹部图像候选.csv"),
              assignment={k:dict(split=s,stratum=g) for k,(s,g) in sorted(assigned.items())})
    lock_path=STUDY/"admin"/"患者划分冻结.json"
    if lock_path.exists():
        assert json.loads(lock_path.read_text())==lock
    else:
        lock_path.write_text(json.dumps(lock,ensure_ascii=False,indent=2)+"\n")
    joined_with_split=[dict(r,split=assigned[r["case"]][0],pair_downloaded=int(r["case"] in downloaded)) for r in joined]
    csv_file(STUDY/"results"/"37例患者与临床标注.csv",store)
    csv_file(STUDY/"results"/"37例逐灶临床标注关联.csv",joined_with_split)
    counters=dict(eligible_patients=len(eligible),annotated_patients=sum(bool(by_case[c]) for c in eligible),
                  eligible_findings=len(joined),metastatic_sites=sum(r["diagnosis_code"]==200 for r in joined),
                  metastatic_patients=len({r["case"] for r in joined if r["diagnosis_code"]==200}),
                  diagnosis_counts=dict(Counter(r["diagnosis_code"] for r in joined)),
                  series_linkage=dict(Counter(r["paired_series_relation"] for r in joined)),
                  splits={a:{g:sum(x["split"]==a and x["clinical_stratum"]==g for x in store) for g in strata}
                          for a in ("train","validation","test")},
                  pilot=[{k:r[k] for k in ("case","split","clinical_stratum","annotated_findings","metastases","cysts")} for r in store if r["case"] in downloaded])
    (STUDY/"results"/"临床扩容统计.json").write_text(json.dumps(counters,ensure_ascii=False,indent=2)+"\n")
    print(json.dumps(counters,ensure_ascii=False,indent=2),flush=True)
    print("New training cases",[(r["case"],r["metastases"],r["pair_downloaded"]) for r in store if r["split"]=="train" and r["metastases"]])


if __name__=="__main__":
    load()

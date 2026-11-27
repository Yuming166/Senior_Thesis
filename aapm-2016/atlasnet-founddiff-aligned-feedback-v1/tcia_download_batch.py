"""Retrieve the first metadata-selected training batch from NCI IDC without a proxy."""
from concurrent.futures import ThreadPoolExecutor
import argparse
import csv
import json
import sys

import nibabel as nib
import numpy as np
from official_roi import ORIGINAL, ROOT
from tcia_index import STUDY

sys.path.insert(0,str(ORIGINAL))
import expand_pairs

expand_pairs.OUT=STUDY/"data"
CATALOG=ORIGINAL/"data-expansion"
FIT_TOLERANCE_MM=0.08
native=expand_pairs.native


def with_small_coordinate_rounding(rows,path):
    if path.parent.name!="L071":
        return native(rows,path)
    # The DICOM positions vary by one printed decimal digit. Retain all voxels
    # without resampling, and reject the image if a regular affine is not valid
    # to much better than its nominal slice spacing.
    positions=np.stack([r[1] for r in rows])
    grid=np.c_[np.arange(len(rows),dtype=float),np.ones(len(rows))]
    direction,origin=np.linalg.lstsq(grid,positions,rcond=None)[0]
    residual=float(np.max(np.linalg.norm(positions-grid@np.stack([direction,origin]),axis=1)))
    assert residual<=FIT_TOLERANCE_MM,residual
    u,v=rows[0][4]
    spacing=rows[0][5]
    affine=np.eye(4)
    affine[:3,:3]=np.stack([u*spacing[1],v*spacing[0],direction],axis=1)
    affine[:3,3]=origin
    data=np.stack([r[3] for r in rows],axis=-1)
    assert np.isfinite(data).all() and data.shape[:2]==(512,512)
    if np.array_equal(data,data.astype(np.int16)):
        data=data.astype(np.int16)
    image=nib.Nifti1Image(data,np.diag([-1,-1,1,1])@affine)
    image.header.set_xyzt_units("mm")
    nib.save(image,path)
    geometry=dict(file=path.name,slices=len(rows),max_dicom_to_affine_mm=residual,
                  tolerance_mm=FIT_TOLERANCE_MM,resampled=False,
                  source_z_mm=[float(v[2]) for v in positions])
    path.with_name(path.stem+"_affine_fit.json").write_text(json.dumps(geometry,indent=2)+"\n")
    return image


def rows(path):
    with path.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def main():
    cli=argparse.ArgumentParser()
    cli.add_argument("--only")
    args=cli.parse_args()
    lock=json.loads((STUDY/"admin/患者划分冻结.json").read_text())["assignment"]
    tumors={}
    for r in rows(STUDY/"results/37例逐灶临床标注关联.csv"):
        if r["split"]=="train" and r["diagnosis_code"]=="200":
            tumors.setdefault(r["case"],[]).append(r)
    available={row["case"]:row for row in rows(CATALOG/"成对腹部图像候选.csv")}
    offers=[case for case,p in tumors.items() if len(p)>=4 and any(float(r["excel_radius"])<=6 for r in p if r["excel_radius"])]
    chosen=sorted(offers,key=lambda c:(int(available[c]["instances_low"]),c))[:3]
    assert chosen==["L229","L175","L071"]
    assert all(lock[c]["split"]=="train" for c in chosen)
    plan=dict(cases=chosen,selection="training patients with at least four annotated metastases and at least one workbook radius <=6 pixels, sorted by smallest image series",
              metastases={case:len(tumors[case]) for case in chosen},used_detector_outcomes=False)
    (STUDY/"admin"/"首批转移灶训练病例冻结.json").write_text(json.dumps(plan,ensure_ascii=False,indent=2)+"\n")
    print(plan,flush=True)
    source=json.loads((CATALOG/"idc_abdomen_series.json").read_text())
    # The reused downloader verifies per-slice geometry, identity and the registered acquisition kernel.
    with ThreadPoolExecutor(max_workers=24) as pool:
        for c in chosen:
            if args.only and args.only!=c:
                continue
            series={r["SeriesDescription"]:r for r in source if r["PatientID"]==c}
            expand_pairs.native=with_small_coordinate_rounding
            expand_pairs.process(c,series,pool)


if __name__=="__main__":
    main()

"""Record DICOM section thickness separately from physical section spacing."""
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pydicom

from common3d_data import EXP, setup
from shared_common import OUT, read, save, write_rows


def one(meta):
    case=meta["case"]
    folder=EXP/"raw"/case/"ct"
    if not folder.is_dir():
        folder=OUT/"multi/external_public"/case/"CT"
    slices=sorted(folder.glob("*.dcm"))
    assert len(slices)==meta["ct_frames"]
    values=[]
    for source in slices:
        d=pydicom.dcmread(source,stop_before_pixels=True,specific_tags=["SliceThickness"])
        if "SliceThickness" in d:
            values.append(float(d.SliceThickness))
    thickness=sorted(set(values))
    frame=dict(case=case,role=meta["role"],native_slice_spacing_mm=meta["native_spacing"][2],
               dicom_slice_thickness_mm=float(np.median(values)) if values else "",
               observed_thickness_values="|".join(str(t) for t in thickness),
               slice_thickness_valid_headers=len(values),ct_frames=len(slices),tumor_count=meta["lesion_count"])
    lesions=[]
    for item in meta["lesions"]:
        q={k:v for k,v in item.items() if k!="slice_thickness_mm"}
        q.update(native_slice_spacing_mm=frame["native_slice_spacing_mm"],
                 dicom_slice_thickness_mm=frame["dicom_slice_thickness_mm"])
        lesions.append(q)
    return frame,lesions


def run():
    setup()
    qa=read(EXP/"admin/crlm_complete.json")
    ids=sorted(c for names in qa["valid"].values() for c in names)
    cases=[read(EXP/"crlm"/(c+".json")) for c in ids]
    scans=[]
    lesions=[]
    with ThreadPoolExecutor(max_workers=5) as pool:
        for scan,event in pool.map(one,cases):
            scans.append(scan)
            lesions.extend(event)
    write_rows(EXP/"results/CRLM病例成像参数.csv",scans)
    write_rows(EXP/"results/CRLM逐灶结构统计.csv",lesions)
    save(EXP/"admin/crlm_metadata_complete.json",dict(cases=len(scans),lesions=len(lesions)))
    print(len(scans),len(lesions),flush=True)


if __name__=="__main__":
    run()

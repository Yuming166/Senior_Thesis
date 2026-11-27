"""Verify access and spatial references for a public conventional-dose clinical cohort."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import sys
from urllib.parse import urlparse
from xml.etree import ElementTree

import numpy as np
import pyarrow.parquet as pq
import pydicom

from multi_common import EXP, folders
from shared_common import BASE, save, sha, write_rows


def run():
    folders()
    project=BASE/"atlasnet-founddiff-observer-audit-v1"
    sys.path.insert(0,str(project))
    from expand_pairs import HOST, fetch, query

    def listed(series):
        url=urlparse(series["series_aws_url"])
        assert url.scheme=="s3" and url.netloc=="idc-open-data"
        prefix=url.path.strip("/*")+"/"
        response=ElementTree.fromstring(query(HOST,{"list-type":"2","prefix":prefix}))
        assert response.findtext("{*}IsTruncated")=="false"
        files=[]
        for obj in response.findall("{*}Contents"):
            key,size=obj.findtext("{*}Key"),int(obj.findtext("{*}Size"))
            if key==prefix and size==0:
                continue
            assert key.endswith(".dcm") and size>0
            files.append((key,size))
        assert len(files)==series["instanceCount"]
        return files

    index=project/"data-expansion/idc_index.parquet"
    fields=["PatientID","SeriesInstanceUID","StudyInstanceUID","Modality","SeriesDescription",
            "instanceCount","series_size_MB","series_aws_url","analysis_result_id"]
    rows=pq.read_table(index,columns=fields,filters=[("collection_id","=","colorectal_liver_metastases")]).to_pylist()
    subjects=defaultdict(list)
    for r in rows:
        subjects[r["PatientID"]].append(r)
    registry=[]
    series_pairs=[]
    for patient, series in sorted(subjects.items()):
        ct=[q for q in series if q["Modality"]=="CT"]
        seg=[q for q in series if q["Modality"]=="SEG" and not q["analysis_result_id"]]
        assert len(ct)==1
        image=ct[0]
        registry.append(dict(patient=patient,ct_series=image["SeriesInstanceUID"],ct_slices=image["instanceCount"],
             original_seg_candidates=len(seg),original_seg_series="|".join(q["SeriesInstanceUID"] for q in seg),
             dose_design="conventional_portal_venous",qualified_for_paired_low_dose=False))
        for label in seg:
            if image["StudyInstanceUID"]==label["StudyInstanceUID"]:
                series_pairs.append((image,label))
    write_rows(EXP/"results/外部TCIA_CRLM病例清单.csv",registry)
    pool=sorted((pair for pair in series_pairs if pair[0]["instanceCount"]>=48),
                key=lambda p:(p[0]["series_size_MB"],p[0]["PatientID"]))
    assert pool
    ct,seg=pool[0]
    case=ct["PatientID"]
    root=EXP/"external_public"/case
    for n in ("CT","SEG"):
        (root/n).mkdir(parents=True,exist_ok=True)
    with ThreadPoolExecutor(max_workers=12) as workers:
        paths=list(workers.map(lambda item:fetch(root/"CT",item),listed(ct)))
        seg_paths=list(workers.map(lambda item:fetch(root/"SEG",item),listed(seg)))
    assert len(seg_paths)==1
    marks=pydicom.dcmread(seg_paths[0])
    match={str(s.SeriesInstanceUID) for s in marks.ReferencedSeriesSequence}
    assert str(ct["SeriesInstanceUID"]) in match
    by_id={}
    for f in paths:
        d=pydicom.dcmread(f)
        assert str(d.SeriesInstanceUID)==ct["SeriesInstanceUID"] and d.pixel_array.shape==(d.Rows,d.Columns)
        by_id[str(d.SOPInstanceUID)]=f
    labels={int(s.SegmentNumber):str(s.SegmentLabel) for s in marks.SegmentSequence}
    pixel=marks.pixel_array
    coordinates=defaultdict(list)
    for frame,fg in zip(pixel,marks.PerFrameFunctionalGroupsSequence,strict=True):
        identifier=int(fg.SegmentIdentificationSequence[0].ReferencedSegmentNumber)
        name=labels[identifier]
        if not name.lower().replace(" ","_").startswith("tumor"):
            continue
        index_ref=str(fg.DerivationImageSequence[0].SourceImageSequence[0].ReferencedSOPInstanceUID)
        img=pydicom.dcmread(by_id[index_ref],stop_before_pixels=True)
        row,col=np.nonzero(frame)
        if not len(row):
            continue
        origin=np.array(fg.PlanePositionSequence[0].ImagePositionPatient,dtype=float)
        assert np.linalg.norm(origin-np.array(img.ImagePositionPatient,dtype=float))<.05
        u,v=np.array(img.ImageOrientationPatient,dtype=float).reshape(2,3)
        sy,sx=map(float,img.PixelSpacing)
        center=origin+u*(col.mean()*sx)+v*(row.mean()*sy)
        coordinates[name].append((int(len(row)),center))
    result=[]
    for label,items in coordinates.items():
        center=np.average([i[1] for i in items],weights=[i[0] for i in items],axis=0)
        result.append(dict(patient=case,lesion=label,x_lps_mm=center[0],y_lps_mm=center[1],
                           z_lps_mm=center[2],seg_voxels=sum(i[0] for i in items),planes=len(items)))
    assert result
    write_rows(EXP/"results/外部TCIA_CRLM读取试例.csv",result)
    save(EXP/"admin/crlm_readable.json",dict(collection_count=len(registry),case=case,ct_slices=len(paths),
              native_reference_verified=True,lesions=len(result),s3_direct=True,seg_sha256=sha(seg_paths[0]),
              data_root=str(root),low_dose_pairs=0,scope="public conventional acquisition only"))
    print(case,len(paths),result,flush=True)


if __name__=="__main__":
    run()

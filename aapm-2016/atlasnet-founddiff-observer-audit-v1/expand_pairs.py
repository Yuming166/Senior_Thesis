"""Inventory and verify public IDC abdominal dose pairs, without use of proxies."""
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path
from threading import local
from urllib.parse import urlparse
from xml.etree import ElementTree as ET
import csv
import json
import time

import nibabel as nib
import numpy as np
import pydicom
import requests

from study import ROOT,BASE,digest,dump,read,save

OUT=ROOT/"data-expansion"
OFFICIAL_MAP={"L014":"L008","L145":"L136","L187":"L631","L123":"L548","L186":"L433",
              "L056":"L593","L219":"L072","L075":"L541","L241":"L061","L209":"L254",
              "L266":"L123","L277":"L106","L058":"L057"}
HOST="https://idc-open-data.s3.amazonaws.com"
RELEASE="https://github.com/ImagingDataCommons/idc-index-data/releases/tag/25.0.5"
THREADS=local()
PILOT_N=4


def session():
    current=getattr(THREADS,"session",None)
    if current is None:
        current=requests.Session()
        current.trust_env=False
        THREADS.session=current
    return current


def query(url,params=None):
    for i in range(5):
        try:
            response=session().get(url,params=params,timeout=(8,35))
            response.raise_for_status()
            return response.content
        except requests.RequestException:
            if i==4:
                raise
            time.sleep(2**i)


def listed(series):
    s=urlparse(series["series_aws_url"])
    assert s.scheme=="s3" and s.netloc=="idc-open-data"
    prefix=s.path.strip("/*")+"/"
    root=ET.fromstring(query(HOST,{"list-type":"2","prefix":prefix}))
    assert root.findtext("{*}IsTruncated")=="false"
    rows=[(node.findtext("{*}Key"),int(node.findtext("{*}Size"))) for node in root.findall("{*}Contents")]
    assert len(rows)==series["instanceCount"] and all(r[0].endswith(".dcm") and r[1]>1000 for r in rows)
    return rows


def fetch(folder,item):
    key,size=item
    path=folder/Path(key).name
    if not path.exists():
        payload=query(HOST+"/"+key)
        assert len(payload)==size
        part=path.with_suffix(".part")
        part.write_bytes(payload)
        part.replace(path)
    assert path.stat().st_size==size
    return path


def read_dicom(paths,uid):
    rows=[]
    for path in paths:
        ds=pydicom.dcmread(path)
        assert str(ds.SeriesInstanceUID)==uid
        orient=np.asarray(ds.ImageOrientationPatient,dtype=np.float64).reshape(2,3)
        pos=np.asarray(ds.ImagePositionPatient,dtype=np.float64)
        spacing=np.asarray(ds.PixelSpacing,dtype=np.float64)
        hu=ds.pixel_array.astype(np.float32)*float(ds.RescaleSlope)+float(ds.RescaleIntercept)
        rows.append((float(np.dot(np.cross(*orient),pos)),pos,int(ds.InstanceNumber),hu.T,orient,spacing,
                     str(ds.ConvolutionKernel),float(ds.SliceThickness),str(ds.PatientID)))
    rows.sort(key=lambda q:q[0])
    assert len(set(q[-1] for q in rows))==1
    assert all(np.array_equal(q[4],rows[0][4]) and np.array_equal(q[5],rows[0][5]) for q in rows)
    assert len(set(q[6] for q in rows))==1 and len(set(q[7] for q in rows))==1
    return rows


def native(rows,path):
    pos=np.stack([r[1] for r in rows])
    u,v=rows[0][4]
    spacing=rows[0][5]
    delta=np.diff(pos,axis=0)
    assert np.allclose(delta,delta[0],atol=0.05,rtol=0)
    geometry=np.eye(4)
    geometry[:3,:3]=np.stack([u*spacing[1],v*spacing[0],delta[0]],axis=1)
    geometry[:3,3]=pos[0]
    data=np.stack([r[3] for r in rows],axis=-1)
    assert np.isfinite(data).all() and data.shape[:2]==(512,512)
    # Public source arrays are integer-HU at unit slope in these series.
    if np.array_equal(data,data.astype(np.int16)):
        data=data.astype(np.int16)
    image=nib.Nifti1Image(data,np.diag([-1,-1,1,1])@geometry)
    image.header.set_xyzt_units("mm")
    nib.save(image,path)
    return image


def process(case,reconstruction,executor):
    place=OUT/"pilot"/case
    place.mkdir(parents=True,exist_ok=True)
    chosen={role:reconstruction[desc] for role,desc in (("low","Low Dose Images"),("routine","Full Dose Images"))}
    by_role={}
    series_receipt={}
    for role,series in chosen.items():
        files=place/role
        files.mkdir(exist_ok=True)
        listing=listed(series)
        download=list(executor.map(lambda item:fetch(files,item),listing))
        by_role[role]=read_dicom(download,series["SeriesInstanceUID"])
        series_receipt[role]=dict(uid=series["SeriesInstanceUID"],study_uid=series["StudyInstanceUID"],
                    listed_files=len(listing),bytes=sum(n for _,n in listing),prefix=series["series_aws_url"])
    low,full=(by_role[k] for k in ("low","routine"))
    assert len(low)==len(full)
    between=max(float(np.max(np.abs(a[1]-b[1]))) for a,b in zip(low,full,strict=True))
    assert between<=0.015
    assert all(np.array_equal(a[4],b[4]) and np.array_equal(a[5],b[5]) and a[6:8]==b[6:8]
               and a[-1]==b[-1]==case for a,b in zip(low,full,strict=True))
    outputs={role:native(rows,place/(role+".nii")) for role,rows in by_role.items()}
    assert outputs["low"].shape==outputs["routine"].shape
    assert np.allclose(outputs["low"].affine,outputs["routine"].affine,rtol=0,atol=0.015)
    row=dict(case=case,study_uid=chosen["low"]["StudyInstanceUID"],series_uids=series_receipt,
             shape=list(outputs["low"].shape),maximum_matching_origin_delta_mm=between,
             voxel_spacing_mm=[float(f) for f in outputs["low"].header.get_zooms()],
             kernel=low[0][6],slice_thickness_mm=low[0][7],
             source_proxy=False,archive_sha256={role:digest(place/(role+".nii")) for role in by_role},
             training_use="paired HU only until the official clinical annotation is available")
    dump(place/"pair_verified.json",row)
    print(case,len(low),"planes matched","kernel",low[0][6],"max position gap",between,flush=True)
    return row


def main():
    data=read(OUT/"idc_abdomen_series.json")
    abdomen=set(r["PatientID"] for r in data)
    pairs={}
    for row in data:
        label=row["SeriesDescription"]
        if label not in ("Low Dose Images","Full Dose Images") or "siemens" not in row["Manufacturer"].lower():
            continue
        case=row["PatientID"]
        entry=pairs.setdefault(case,{})
        assert label not in entry
        entry[label]=row
    assert len(abdomen)==100 and len(pairs)==50 and set(OFFICIAL_MAP)<=set(pairs)
    selected=sorted(set(pairs)-set(OFFICIAL_MAP))
    catalog=[]
    for case,series in sorted(pairs.items()):
        l,r=series["Low Dose Images"],series["Full Dose Images"]
        assert l["StudyInstanceUID"]==r["StudyInstanceUID"]
        catalog.append(dict(case=case,instances_low=l["instanceCount"],instances_routine=r["instanceCount"],
                     low_series=l["SeriesInstanceUID"],routine_series=r["SeriesInstanceUID"],
                     estimated_mb=round(l["series_size_MB"]+r["series_size_MB"],3),
                     eligible_for_pair_qc=int(case in selected),known_aapm_test_overlap=OFFICIAL_MAP.get(case,""),
                     pilot_selected=int(case in selected[:PILOT_N])))
    save(OUT/"成对腹部图像候选.csv",catalog)
    dump(OUT/"source.json",{"dataset":"TCIA LDCT-and-Projection-data via NCI IDC public S3",
         "idc_index_release":RELEASE,"siemens_paired_patients":len(pairs),"abdomen_patients":len(abdomen),
         "official_aapm_test_crosswalk":OFFICIAL_MAP,"eligible_after_crosswalk":len(selected),
         "selected_for_initial_geometry_check":selected[:PILOT_N],"image_download_proxy":False})
    outcomes=[]
    with ThreadPoolExecutor(max_workers=24) as executor:
        for case in selected[:PILOT_N]:
            try:
                outcomes.append(process(case,pairs[case],executor))
            except (AssertionError,ValueError) as err:
                print(case,"pair gate failed",repr(err),flush=True)
    dump(OUT/"下载与配对核验.json",{"verified":outcomes,"source_proxy":False,"annotation_file":"clinical.zip" if (OUT/"clinical.zip").is_file() else "not obtained"})
    assert outcomes


if __name__=="__main__":
    main()

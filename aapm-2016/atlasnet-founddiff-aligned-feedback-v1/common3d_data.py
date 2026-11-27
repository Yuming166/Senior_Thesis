"""Verify and prepare the original public CRLM CT and DICOM segmentations."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from collections import defaultdict
import hashlib
from pathlib import Path
import sys
from time import monotonic, sleep
from urllib.parse import urlparse
from xml.etree import ElementTree

import nibabel as nib
import numpy as np
import pydicom
import pyarrow.parquet as pq
from scipy.ndimage import distance_transform_edt, zoom, binary_dilation

from shared_common import BASE, OUT, cohorts, read, save, sha, write_rows


EXP=OUT/"common3d"
SPACING=(1.6,1.6,2.0)
RNG_SEED=260622


def setup():
    for n in ("admin","raw","crlm","logs","results","mayo","weights","predictions"):
        (EXP/n).mkdir(parents=True,exist_ok=True)
    path=EXP/"admin/plan.json"
    if path.is_file():
        return read(path)
    index=BASE/"atlasnet-founddiff-observer-audit-v1/data-expansion/idc_index.parquet"
    fields=["PatientID","SeriesInstanceUID","StudyInstanceUID","Modality","SeriesDescription",
            "instanceCount","series_size_MB","series_aws_url","analysis_result_id"]
    records=pq.read_table(index,columns=fields,filters=[("collection_id","=","colorectal_liver_metastases")]).to_pylist()
    subjects=defaultdict(list)
    for s in records:
        subjects[s["PatientID"]].append(s)
    assert len(subjects)==197
    ranked=sorted(subjects,key=lambda c:hashlib.sha256((str(RNG_SEED)+c).encode()).hexdigest())
    manifest={}
    for rank,c in enumerate(ranked):
        ct=[x for x in subjects[c] if x["Modality"]=="CT"]
        seg=[x for x in subjects[c] if x["Modality"]=="SEG" and not x["analysis_result_id"]
             and x["StudyInstanceUID"]==ct[0]["StudyInstanceUID"]]
        assert len(ct)==len(seg)==1
        manifest[c]=dict(role="train" if rank<150 else "validation" if rank<170 else "locked_test",
                         ct=ct[0],seg=seg[0])
    spl=cohorts()
    plan=dict(seed=RNG_SEED,crlm=manifest,mayo_train=sorted(x.stem for x in (OUT/"selective/oof").glob("L*.json")),
              mayo_development=list(spl["validation"]),mayo_locked=list(spl["test"]),
              pretraining="random initialization, original CRLM manual 3D tumor/liver/vessel",spacing=list(SPACING),
              adaptation="patient and image arm balanced; Mayo matched centers and known benign annotations only")
    assert len(plan["mayo_train"])==10 and set(plan["mayo_train"])<=set(spl["train"])
    save(path,plan)
    return plan


def s3_list(series,query,host):
    src=urlparse(series["series_aws_url"])
    assert src.netloc=="idc-open-data" and src.scheme=="s3"
    prefix=src.path.strip("/*")+"/"
    xml=ElementTree.fromstring(query(host,{"list-type":"2","prefix":prefix}))
    assert xml.findtext("{*}IsTruncated")=="false"
    out=[]
    for obj in xml.findall("{*}Contents"):
        key,size=obj.findtext("{*}Key"),int(obj.findtext("{*}Size"))
        if key==prefix and size==0:
            continue
        assert key.endswith(".dcm") and size>0
        out.append((key,size))
    assert len(out)==series["instanceCount"]
    return out


def raw_files(case,card,pool):
    from expand_pairs import HOST, fetch, query
    root=EXP/"raw"/case
    found=[]
    for role in ("ct","seg"):
        native=(OUT/"multi/external_public"/case/role.upper())
        if native.is_dir() and len(list(native.glob("*.dcm")))==card[role]["instanceCount"]:
            found.append(sorted(native.glob("*.dcm")))
            continue
        folder=root/role
        folder.mkdir(parents=True,exist_ok=True)
        listing=s3_list(card[role],query,HOST)
        found.append(list(pool.map(lambda obj:fetch(folder,obj),listing)))
    return found


def place_seg(paths,segpath,uid):
    docs=[pydicom.dcmread(f) for f in paths]
    mark=pydicom.dcmread(segpath)
    assert {str(s.SeriesInstanceUID) for s in mark.ReferencedSeriesSequence}=={uid}
    first=docs[0]
    uv=np.asarray(first.ImageOrientationPatient,float).reshape(2,3)
    normal=np.cross(*uv)
    docs.sort(key=lambda d:np.dot(np.asarray(d.ImagePositionPatient,float),normal))
    pos=np.stack([np.asarray(d.ImagePositionPatient,float) for d in docs])
    index={str(d.SOPInstanceUID):i for i,d in enumerate(docs)}
    increment=np.diff(pos,axis=0)
    spacing=np.asarray(first.PixelSpacing,float)
    assert len(index)==len(pos)>3
    assert all(str(d.SeriesInstanceUID)==uid and np.allclose(d.PixelSpacing,spacing,atol=1.e-4)
               and np.allclose(np.asarray(d.ImageOrientationPatient,float).reshape(2,3),uv,atol=1.e-4) for d in docs)
    # Native slice geometry must be regular to support an unambiguous voxel-to-mm map.
    delta=np.median(increment,axis=0)
    residual=float(np.linalg.norm(increment-delta,axis=1).max())
    assert residual<.12,(uid,residual)
    ct=np.stack([d.pixel_array.astype(np.float32).T*float(d.RescaleSlope)+float(d.RescaleIntercept) for d in docs],axis=2)
    liver=np.zeros(ct.shape,dtype=bool)
    vessel=np.zeros_like(liver)
    tumors=np.zeros(ct.shape,dtype=np.uint16)
    labels={int(s.SegmentNumber):str(s.SegmentLabel).lower().replace(" ","_") for s in mark.SegmentSequence}
    for frame,fg in zip(mark.pixel_array,mark.PerFrameFunctionalGroupsSequence,strict=True):
        label=int(fg.SegmentIdentificationSequence[0].ReferencedSegmentNumber)
        desc=labels[label]
        if desc=="liver" or desc.startswith("tumor") or "portal" in desc or "hepatic" in desc:
            src=str(fg.DerivationImageSequence[0].SourceImageSequence[0].ReferencedSOPInstanceUID)
            z=index[src]
            xyz=np.asarray(fg.PlanePositionSequence[0].ImagePositionPatient,float)
            assert np.linalg.norm(xyz-pos[z])<.05 and frame.T.shape==ct.shape[:2]
            flag=frame.T.astype(bool,copy=False)
            if desc=="liver":
                liver[:,:,z]|=flag
            elif desc.startswith("tumor"):
                tumors[:,:,z][flag]=label
            else:
                vessel[:,:,z]|=flag
    assert liver.any() and tumors.any(),labels
    geo=np.eye(4)
    geo[:3,:3]=np.stack([uv[0]*spacing[1],uv[1]*spacing[0],delta],axis=1)
    geo[:3,3]=pos[0]
    # Match the existing Mayo native LPS orientation.
    aff=np.diag([-1,-1,1,1])@geo
    cur=nib.orientations.io_orientation(aff)
    dst=nib.orientations.axcodes2ornt(("L","P","S"))
    orient=nib.orientations.ornt_transform(cur,dst)
    transform=lambda a:np.ascontiguousarray(nib.orientations.apply_orientation(a,orient))
    return transform(ct),transform(liver),transform(vessel),transform(tumors),(
        aff@nib.orientations.inv_ornt_aff(orient,ct.shape)),labels,residual


def packed(case,card,files):
    paths,seg=files
    ct,liver,vessel,tumors,aff,labels,residual=place_seg(paths,seg[0],card["ct"]["SeriesInstanceUID"])
    sp=np.linalg.norm(aff[:3,:3],axis=0)
    where=np.where(liver|(tumors>0))
    ranges=tuple(slice(max(0,int(w.min())-round(22/s)),min(n,int(w.max())+round(22/s)+1))
                 for w,s,n in zip(where,sp,ct.shape))
    ct,liver,vessel,tumors=(np.ascontiguousarray(q[ranges]) for q in (ct,liver,vessel,tumors))
    events=[]
    distance=distance_transform_edt(~vessel,sampling=sp).astype(np.float32) if vessel.any() else None
    for n in np.unique(tumors):
        if not n:
            continue
        mask=tumors==n
        ijk=np.where(mask)
        box=tuple(slice(max(0,int(pos.min())-round(12/s)),min(k,int(pos.max())+round(12/s)+1))
                  for pos,s,k in zip(ijk,sp,ct.shape))
        near=distance_transform_edt(~mask[box],sampling=sp)
        ring=(near>=3)&(near<=8)&liver[box]&(tumors[box]==0)&~vessel[box]
        hu=float(np.median(ct[mask])-np.median(ct[box][ring])) if ring.sum()>=25 else None
        vol=float(mask.sum()*np.prod(sp))
        events.append(dict(case=case,role=card["role"],lesion=labels[n],volume_mm3=vol,
            equivalent_diameter_mm=float((6*vol/np.pi)**(1/3)),contrast_hu=hu,
            vessel_distance_mm=float(distance[mask].min()) if distance is not None else None,
            slice_thickness_mm=float(sp[2]),planes=int(len(np.unique(ijk[2]))),ring_voxels=int(ring.sum())))
    factors=sp/np.asarray(SPACING)
    dest=EXP/"crlm"/(case+".npz")
    temp=dest.with_suffix(".part")
    with temp.open("wb") as f:
        np.savez_compressed(f,ct=np.rint(zoom(np.clip(ct,-200,300),factors,order=1)).astype(np.int16),
             liver=zoom(liver.astype(np.uint8),factors,order=0),vessel=zoom(vessel.astype(np.uint8),factors,order=0),
             tumor=zoom((tumors>0).astype(np.uint8),factors,order=0))
    temp.replace(dest)
    shape=dict(case=case,role=card["role"],valid=True,sha256=sha(dest),ct_frames=len(paths),
                  segmentation_sha256=sha(seg[0]),native_spacing=sp.tolist(),native_geometry_residual_mm=residual,
                  vessel_label_present=bool(vessel.any()),lesion_count=len(events),lesions=events)
    save(dest.with_suffix(".json"),shape)
    return shape


def prep():
    plan=setup()
    sys.path.insert(0,str(BASE/"atlasnet-founddiff-observer-audit-v1"))
    cards=sorted(plan["crlm"].items(),key=lambda q:(not q[0].endswith("1015"),q[1]["role"]!="train",q[1]["ct"]["series_size_MB"]))
    failures=[]
    def job(case,card,net):
        f=EXP/"crlm"/(case+".json")
        if f.is_file():
            r=read(f)
            assert r["sha256"]==sha(f.with_suffix(".npz"))
            return r
        return packed(case,card,raw_files(case,card,net))
    with ThreadPoolExecutor(max_workers=38) as net, ThreadPoolExecutor(max_workers=6) as process:
        tasks={process.submit(job,case,card,net):case for case,card in cards}
        for f in as_completed(tasks):
            case=tasks[f]
            try:
                result=f.result()
                print(case,result["role"],result["lesion_count"],flush=True)
            except Exception as e:
                msg=f"{type(e).__name__} {e}"
                failures.append(dict(case=case,error=msg))
                print(case,msg,flush=True)
    good=[read(p) for p in sorted((EXP/"crlm").glob("*.json"))]
    write_rows(EXP/"results/CRLM_CT_SEG质检.csv",[dict(case=c,role=cardspec["role"],verified=c in {x["case"] for x in good},
               error=next((x["error"] for x in failures if x["case"]==c),"")) for c,cardspec in cards])
    write_rows(EXP/"results/CRLM逐灶结构统计.csv",[r for x in good for r in x["lesions"]])
    save(EXP/"admin/crlm_complete.json",dict(valid={role:[r["case"] for r in good if r["role"]==role]
        for role in ("train","validation","locked_test")},failed=failures))
    print("CRLM complete",len(good),len(failures),flush=True)


def wait_for_training_data():
    plan=setup()
    required={c for c,x in plan["crlm"].items() if x["role"]=="train"}
    target=EXP/"admin/crlm_train_ready.json"
    until=monotonic()+65*60
    while True:
        lines=(EXP/"logs/crlm.log").read_text().splitlines()
        completed={r.split(maxsplit=1)[0] for r in lines if r.startswith("CRLM-CT-")}
        if required<=completed:
            valid=sorted(c for c in required if (EXP/"crlm"/(c+".json")).is_file())
            save(target,dict(valid={"train":valid},excluded=sorted(required-set(valid))))
            return
        if monotonic()>until:
            raise TimeoutError(sorted(required-completed))
        sleep(6)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--train-ready",action="store_true")
    if parser.parse_args().train_ready:
        wait_for_training_data()
    else:
        prep()

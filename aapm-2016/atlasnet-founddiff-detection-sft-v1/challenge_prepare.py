"""Extract prespecified cases from the official untouched testing archives."""
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile
import shutil

import nibabel as nib
import numpy as np
import pydicom

from study import BASE, PROJECT, ROOT, CHALLENGE, LD, HELD_CASES, TRAIN_CASES, THRESHOLD, digest, dump, read

AAPM_IN_TCIA={"L008","L136","L631","L548","L433","L593","L072","L541","L061","L254","L123","L106","L057"}


def main():
    assert CHALLENGE and not set(HELD_CASES)&(AAPM_IN_TCIA|set(TRAIN_CASES))
    original=BASE/"archives"
    (ROOT/"admin").mkdir(parents=True,exist_ok=True)
    (ROOT/"results").mkdir(exist_ok=True)
    LD.mkdir(exist_ok=True)
    sources={r["archive"]:r for r in read(original/"manifest.json")}
    for name in ("test-quarter.zip","test-labels.zip"):
        assert sources[name]["sha256"]==digest(original/name)
    prior=read(PROJECT/"admin/training_complete.json")["checkpoints"]
    checkpoints=dict(**prior,legacy=read(PROJECT/"admin/legacy_complete.json")["sha256"])
    for name,sha in checkpoints.items():
        source=PROJECT/"admin"/f"{name}.pt"
        assert digest(source)==sha
        shutil.copyfile(source,ROOT/"admin"/source.name)
    for name in ("training_complete.json","legacy_complete.json"):
        shutil.copyfile(PROJECT/"admin"/name,ROOT/"admin"/name)
    frozen=ROOT/"admin/protocol.json"
    order=dict(cases=list(HELD_CASES), train=list(TRAIN_CASES),threshold=THRESHOLD,
        selection="first two metastasis-positive IDs and first official Normal ID among 7 test cases absent from Mayo 2020 crosswalk",
        no_full_dose=True, source_test_zip_sha256=sources["test-quarter.zip"]["sha256"],
        source_label_zip_sha256=sources["test-labels.zip"]["sha256"],
        known_overlap=sorted(AAPM_IN_TCIA), checkpoints=checkpoints)
    if frozen.exists():
        assert read(frozen)==order
    else:
        dump(frozen,order)
    with ZipFile(original/"test-quarter.zip") as archive:
        for case in HELD_CASES:
            extract_ct(case, archive)


def extract_ct(case, archive):
    nii=LD/(case+".nii")
    meta=nii.with_suffix(".json")
    if meta.exists():
        assert digest(nii)==read(meta)["sha256"]
        return
    names=[m for m in archive.namelist() if m.startswith(case+"/") and m.endswith(".IMA")]
    records=[]
    for file in names:
        d=pydicom.dcmread(BytesIO(archive.read(file)))
        u,v=np.asarray(d.ImageOrientationPatient,dtype=float).reshape(2,3)
        origin=np.asarray(d.ImagePositionPatient,dtype=float)
        px=d.pixel_array.astype(np.float32)*float(d.RescaleSlope)+float(d.RescaleIntercept)
        records.append((float(np.cross(u,v)@origin),origin,int(d.InstanceNumber),px.T))
        assert float(d.SliceThickness)==3.0
    records.sort(key=lambda r:r[0])
    origins=np.stack([x[1] for x in records])
    steps=np.diff(origins,axis=0)
    assert np.allclose(steps,steps[0],rtol=0,atol=0.02)
    assert abs(steps[0,2]-2)<0.02
    mat=np.eye(4)
    mat[:3,:3]=np.stack([u*float(d.PixelSpacing[1]),v*float(d.PixelSpacing[0]),steps[0]],axis=1)
    mat[:3,3]=origins[0]
    out=nib.Nifti1Image(np.stack([r[3] for r in records],axis=-1).astype(np.int16),np.diag([-1,-1,1,1])@mat)
    out.header.set_xyzt_units("mm")
    nib.save(out,nii)
    dump(meta,dict(case=case,instance=[r[2] for r in records],z_mm=origins[:,2].tolist(),sha256=digest(nii)))
    print(case,"native quarter dose",out.shape,flush=True)


if __name__=="__main__":
    main()

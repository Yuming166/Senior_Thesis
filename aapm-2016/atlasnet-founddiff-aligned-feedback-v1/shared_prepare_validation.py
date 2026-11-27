"""Download frozen patients from NCI IDC and verify image geometry without reading model results."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import sys
from zipfile import ZipFile

import nibabel as nib
import numpy as np

from shared_common import OLD,OUT,ROOT,TCIA,cohorts,csv_rows,locate,protocol,read,save,write_rows

sys.path.insert(0,str(ROOT.parent/"atlasnet-founddiff-observer-audit-v1"))
import expand_pairs
expand_pairs.OUT=OUT/"data"
native=expand_pairs.native


def matched_native(rows,path):
    pos=np.stack([r[1] for r in rows])
    diff=np.diff(pos,axis=0)
    delta=np.median(diff,axis=0)
    grid=pos[0]+np.arange(len(rows))[:,None]*delta
    if float(np.max(np.linalg.norm(pos-grid,axis=1)))<=.015 and np.allclose(diff,diff[0],atol=.05,rtol=0):
        return native(rows,path)
    t=np.c_[np.arange(len(rows)),np.ones(len(rows))]
    direction,origin=np.linalg.lstsq(t,pos,rcond=None)[0]
    error=float(np.max(np.linalg.norm(pos-(t@np.stack([direction,origin])),axis=1)))
    assert error<=.08, (str(path),error)
    u,v=rows[0][4]
    spacing=rows[0][5]
    affine=np.eye(4)
    affine[:3,:3]=np.stack([u*spacing[1],v*spacing[0],direction],axis=1)
    affine[:3,3]=origin
    volume=np.stack([r[3] for r in rows],axis=-1)
    assert np.isfinite(volume).all()
    if np.array_equal(volume,volume.astype(np.int16)):
        volume=volume.astype(np.int16)
    image=nib.Nifti1Image(volume,np.diag([-1,-1,1,1])@affine)
    image.header.set_xyzt_units("mm")
    nib.save(image,path)
    save(path.with_name(path.stem+"_affine_fit.json"),dict(max_dicom_to_affine_mm=error,resampled=False))
    return image


def prepare(group):
    protocol()
    source=read(OLD/"idc_abdomen_series.json")
    cases=cohorts()[group]
    if group=="train":
        n={r["case"]:int(r["annotated_findings"]) for r in csv_rows(TCIA/"results/37例患者与临床标注.csv")}
        cases=tuple(p for p in cases if n[p])
    expand_pairs.native=matched_native
    output={}
    with ThreadPoolExecutor(max_workers=24) as workers:
        for case in cases:
            try:
                try:
                    path=locate(case)
                except FileNotFoundError:
                    series={r["SeriesDescription"]:r for r in source if r["PatientID"]==case}
                    expand_pairs.process(case,series,workers)
                    path=locate(case)
                x=read(path/"pair_verified.json")
                output[case]=dict(path=str(path),paired=True,slices=x["shape"][-1])
            except (AssertionError,RuntimeError,ValueError,FileNotFoundError,OSError) as err:
                print(case,type(err).__name__,str(err),flush=True)
                output[case]=dict(paired=False,reason=str(err))
            save(OUT/"admin"/(group+"_paired.json"),output)
    print(group,output,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("group",choices=("train","validation"))
    prepare(p.parse_args().group)

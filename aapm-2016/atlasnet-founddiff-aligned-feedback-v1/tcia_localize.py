"""Verify workbook centers with the official screenshots and original DICOM geometry."""
from collections import defaultdict
from io import BytesIO
import argparse
import csv
import json
from pathlib import Path
from zipfile import ZipFile

import nibabel as nib
import numpy as np
from PIL import Image
import pydicom

from tcia_index import ARCHIVE, PREVIOUS, STUDY, csv_file
import cv2

SIFT=cv2.SIFT_create(nfeatures=2200,contrastThreshold=0.012)
MATCH=cv2.BFMatcher()


def fetch_frames(path,expected_uid):
    frames=[]
    for file in (path/"routine").iterdir():
        item=pydicom.dcmread(file,stop_before_pixels=True,specific_tags=["SeriesInstanceUID","ImagePositionPatient","InstanceNumber"])
        assert str(item.SeriesInstanceUID)==expected_uid
        frames.append((float(item.ImagePositionPatient[-1]),int(item.InstanceNumber)))
    return sorted(frames)


def ct_features(ct):
    return SIFT.detectAndCompute(np.clip((ct+115)*255/360,0,255).astype(np.uint8),None)


def align(sample,target):
    key,desc=sample
    screen,features,pixels=target
    if desc is None or features is None:
        return
    good=[a for a,b in MATCH.knnMatch(desc,features,k=2) if a.distance<0.76*b.distance]
    if len(good)<18:
        return
    x=np.float32([key[a.queryIdx].pt for a in good])
    y=np.float32([pixels[a.trainIdx].pt for a in good])
    matrix,mask=cv2.estimateAffinePartial2D(x,y,method=cv2.RANSAC,ransacReprojThreshold=2.0,maxIters=3000)
    if matrix is None or int(mask.sum())<14:
        return
    scale=np.linalg.norm(matrix[:,0])
    angle=np.arctan2(matrix[1,0],matrix[0,0])
    if not (0.50<scale<4.0 and abs(angle)<0.05):
        return
    use=mask[:,0].astype(bool)
    residual=np.linalg.norm(x[use] @ matrix[:,:2].T+matrix[:,2]-y[use],axis=1)
    return matrix,int(mask.sum()),float(np.median(residual))


def similarity(ct,screen,matrix):
    mapped=cv2.warpAffine(ct.astype(np.float32),matrix,(screen.shape[1],screen.shape[0]),borderValue=-1024)
    inside=(screen>12)&(screen<245)&(mapped>-130)&(mapped<350)
    if int(inside.sum())<1000:
        return 0.0
    return float(np.corrcoef(mapped[inside],screen[inside])[0,1])


def marker(rgb,matrix,x,y,radius,scale_xy):
    image=rgb.astype(np.float32)
    green=image[:,:,1]-(image[:,:,0]+image[:,:,2])/2
    py,px=np.nonzero(green>=8)
    xy=np.c_[px,py].astype(float)
    radius=radius*np.linalg.norm(matrix[:,0])/float(scale_xy.mean())
    if len(xy)<30:
        return
    box=np.quantile(xy,[.05,.95],axis=0)
    center=box.mean(axis=0)
    if np.any((box[1]-box[0])>3.6*radius+12):
        return
    delta=xy-center
    rr=np.linalg.norm(delta,axis=1)
    band=(rr>max(1,radius*0.5-3))&(rr<radius*1.5+6)
    delta=delta[band]
    if len(delta)<12:
        return
    theta=np.arctan2(delta[:,1],delta[:,0])
    angular=np.unique(np.floor((theta+np.pi)/(2*np.pi)*8)%8).size
    if angular<6 or len(delta)/len(xy)<0.7:
        return
    design=np.c_[2*delta,np.ones(len(delta))]
    params=np.linalg.lstsq(design,(delta**2).sum(axis=1),rcond=None)[0]
    fitted_radius=np.sqrt(max(0.,params[2]+float(np.dot(params[:2],params[:2]))))
    if np.linalg.norm(params[:2])>radius*.7+2 or not 0.60<=fitted_radius/radius<=1.9:
        return
    corrected=(center+params[:2])*scale_xy
    found=cv2.invertAffineTransform(matrix) @ [*corrected,1]
    return found,angular


def localize(item,archive,source):
    p=Path(source)
    ct=nib.load(p/"routine.nii")
    img=ct.get_fdata(dtype=np.float32)
    frames=fetch_frames(p,item[0]["clinical_series_uid"])
    assert len(frames)==img.shape[2]
    z_mm=np.array([z for z,k in frames])
    rounding=p/"routine_affine_fit.json"
    tolerance=json.loads(rounding.read_text())["max_dicom_to_affine_mm"]+.001 if rounding.is_file() else .01
    assert np.allclose(z_mm,(ct.affine@np.vstack([np.zeros(len(z_mm)),np.zeros(len(z_mm)),np.arange(len(z_mm)),np.ones(len(z_mm))]))[2,:],atol=tolerance,rtol=0)
    instances=np.array([k for z,k in frames])
    cache={}
    rows=[]
    for r in item:
        case=r["case"]
        assert r["paired_series_relation"]=="routine"
        coords=[float(r[k]) for k in ("excel_x","excel_y","excel_z","excel_radius")]
        x,y,z,rad=coords
        assert z.is_integer()
        z=int(z)
        content=np.asarray(Image.open(BytesIO(archive.read(r["screenshot_member"]))).convert("RGB"))
        gray=cv2.cvtColor(content,cv2.COLOR_RGB2GRAY)
        if max(gray.shape)>700:
            fac=700/max(gray.shape)
            screen=cv2.resize(gray,(round(gray.shape[1]*fac),round(gray.shape[0]*fac)),interpolation=cv2.INTER_AREA)
        else:
            screen=gray
        scale=np.array([screen.shape[1]/gray.shape[1],screen.shape[0]/gray.shape[0]])
        points,descriptor=SIFT.detectAndCompute(screen,None)
        candidates=set(np.flatnonzero(np.abs(instances-z)<=2))
        candidates.update(j for j in (z,z-1,z+1,img.shape[2]-z,img.shape[2]-z-1) if 0<=j<img.shape[2])
        trial=[]
        def evaluate(k):
            plane=np.ascontiguousarray(img[:,:,k].T)
            if k not in cache:
                cache[k]=ct_features(plane)
            fit=align(cache[k],(screen,descriptor,points))
            if fit:
                matrix,matches,error=fit
                sim=similarity(plane,screen,matrix)
                trial.append((sim,matches,error,int(k),matrix))
        for k in candidates:
            evaluate(k)
        if not trial or max(x[0] for x in trial)<.87:
            for k in range(img.shape[2]):
                if k not in candidates:
                    evaluate(k)
        base=dict(case=case,lesion=r["lesion"],diagnosis=r["diagnosis"],split=r["split"],
                  workbook_x=x,workbook_y=y,workbook_z=z,workbook_radius=rad)
        if not trial:
            rows.append(dict(**base,matched=False,native_x=None,native_y=None,native_z=None,dicom_instance=None,z_mm=None,
                        marker_to_workbook_mm=None,correlation=None,next_plane_margin=None,inliers=None,registration_error_px=None,
                        marker_angular_coverage=None,reason="registration failed"))
            continue
        trial.sort(key=lambda v:(v[0],v[1]),reverse=True)
        sim,count,error,k,matrix=trial[0]
        margin=sim-trial[1][0] if len(trial)>1 else sim
        bound=marker(content,matrix,x,y,rad,scale)
        if bound:
            xy,n_angle=bound
            d=float(np.linalg.norm((xy-[x,y])*np.asarray(ct.header.get_zooms()[:2])))
        else:
            xy,n_angle=[None,None],None
            d=None
        gate=(sim>=0.87 and count>=30 and error<=1.2 and
              (margin>=0.004 or (abs(instances[k]-z)<=1 and margin>=0.001)) and d is not None and d<=18)
        reason=("screen marker used; official viewer differs" if d>1.8 else "") if gate else "inspect alignment or marker before using this label"
        rows.append(dict(**base,matched=bool(gate),native_x=xy[0],native_y=xy[1],native_z=k,dicom_instance=int(instances[k]),
                      z_mm=float(z_mm[k]),marker_to_workbook_mm=d,correlation=sim,next_plane_margin=margin,inliers=count,
                      registration_error_px=error,marker_angular_coverage=n_angle,reason=reason))
        print(r["lesion"],rows[-1],flush=True)
    return rows


def run(cases):
    cv2.setNumThreads(2)
    cv2.setRNGSeed(239)
    grouped=defaultdict(list)
    cv2.ocl.setUseOpenCL(False)
    with (STUDY/"results/37例逐灶临床标注关联.csv").open(encoding="utf-8-sig") as s:
        for record in csv.DictReader(s):
            if record["case"] in cases:
                grouped[record["case"]].append(record)
    with ZipFile(ARCHIVE) as a:
        for k in cases:
            src=STUDY/"data"/"pilot"/k
            if not src.exists():
                src=PREVIOUS/"pilot"/k
            assert (src/"pair_verified.json").is_file()
            if grouped[k]:
                csv_file(STUDY/"results"/(k+"_截图定位核验.csv"),localize(grouped[k],a,src))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("cases",nargs="+")
    run(p.parse_args().cases)

"""Cross-check frozen geometry and match official TIFF screenshots to native routine-dose slices."""
import csv
import io
import json
from pathlib import Path
import zipfile

import nibabel as nib
import numpy as np
from PIL import Image
from scipy.ndimage import map_coordinates, maximum_filter

ROOT=Path(__file__).resolve().parent
DATA=ROOT.parents[1]

def rows(path):
    with path.open(encoding='utf-8-sig') as stream:
        return list(csv.DictReader(stream))


def verify():
    paired=rows(ROOT/'配对位置.csv'); refs=rows(DATA/'blind-astra-v1/results/reference.csv')
    cases=json.loads((ROOT/'sites.json').read_text())['cases']
    records=[]
    yy,xx=np.mgrid[70:435:5,50:475:5]
    angles=np.arange(80)*2*np.pi/80
    with zipfile.ZipFile(DATA/'archives/train-labels.zip') as screenshots:
        for case, points in cases.items():
            ct=nib.load(DATA/'detectors-full-v1/ct'/f'{case}.nii'); low=nib.load(DATA/'detectors-v1/ct'/f'{case}.nii')
            organ=nib.load(DATA/'feedback-study-v2/whole/organ'/f'{case}.nii.gz'); mask=np.asarray(organ.dataobj).astype(bool)
            assert ct.shape==low.shape==organ.shape and np.allclose(ct.affine,low.affine,atol=.001) and np.allclose(ct.affine,organ.affine,atol=.001)
            series=np.clip(np.asanyarray(ct.dataobj)[xx,yy,:].reshape(-1,ct.shape[2]).T,-150,250).astype(float)
            series-=series.mean(1,keepdims=True);series/=np.linalg.norm(series,axis=1,keepdims=True)
            for index,s in enumerate(points):
                row=next(r for r in paired if r['lesion']==s['id']); sx,sy=float(row['sx_mm']),float(row['sy_mm']);x,y=s['x'],s['y'];z=s['z'];a,b=s['sham_x'],s['sham_y']; r=s['radius_mm']; radius_px=float(row['official_radius_px']); zmm=float(row['z_mm']);rname=row['registration_screenshot']
                with screenshots.open('TrainingScreenShots/'+rname) as data: shot=Image.open(io.BytesIO(data.read())).convert('RGB')
                target=map_coordinates(np.asarray(shot.convert('L'),float),[6.45+1.742*yy,205.44+1.742*xx],order=1).ravel();target-=target.mean();target/=np.linalg.norm(target)
                similarity=series@target; best=int(np.argmax(similarity)); second=int(np.argsort(similarity)[-2]);assert best==z
                rgb=np.asarray(shot,dtype=np.int16);red=maximum_filter((rgb[:,:,0]>rgb[:,:,1]+60)&(rgb[:,:,0]>rgb[:,:,2]+60),size=7)
                ringfrac=max(red[np.rint(6.45+1.742*y+(1.742*radius_px+dd)*np.sin(angles)).astype(int),np.rint(205.44+1.742*x+(1.742*radius_px+dd)*np.cos(angles)).astype(int)].mean() for dd in (-2,0,2));assert np.isclose(ringfrac,1)
                gx,gy=np.ogrid[:512,:512];support=((gx-a)*sx)**2+((gy-b)*sy)**2<=r**2
                covered=[mask[:,:,z+of][support].mean() for of in s['planes']];assert min(covered)==1
                orth=[]
                for other in [v for v in refs if v['case']==case]:
                    ro=float(other['radius'])*float(other['sx']); otherz=float(other['z_mm'])
                    if min(abs(otherz-zmm-of*2) for of in s['planes'])<=ro+8:
                        orth.append(np.hypot((a-float(other['x']))*sx,(b-float(other['y']))*sy)-ro-r)
                assert min(orth)>12
                for previous in points[:index]:
                    if abs(previous['z']-z)<=4:
                        assert np.hypot((previous['sham_x']-a)*sx,(previous['sham_y']-b)*sy)>previous['radius_mm']+r+12
                records.append(dict(lesion=s['id'],official_TIFF=rname,native_z=z,all_slice_NCC_best_z=best,all_slice_NCC_next_z=second,best_NCC=round(float(similarity[best]),6),next_NCC=round(float(similarity[second]),6, ),official_circle_red_fraction=round(float(ringfrac),3),min_5plane_sham_liver_fraction=min(covered),closest_protected_circle_edge_clearance_mm=round(float(min(orth)),3)))
    assert len(records)==7
    with (ROOT/'配准与间距复核.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=records[0]);w.writeheader();w.writerows(records)

if __name__=='__main__':verify()

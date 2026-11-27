"""Register official test screenshots to the same native low-dose series."""
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile
from collections import defaultdict
from xml.etree import ElementTree as ET
import re

import nibabel as nib
import numpy as np
from PIL import Image
from scipy.ndimage import map_coordinates
from scipy.spatial import cKDTree
from scipy.optimize import minimize
import torch
import torch.nn.functional as F

from study import BASE, ROOT, LD, HELD_CASES, CHALLENGE, digest, read, dump, save

NS={"s":"http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
ARCHIVE=BASE/"archives/test-labels.zip"


def workbook(labels):
    src=next(n for n in labels.namelist() if n.endswith(".xlsx"))
    with ZipFile(BytesIO(labels.read(src))) as book:
        names=["".join(row.itertext()) for row in ET.fromstring(book.read("xl/sharedStrings.xml"))]
        rel={e.attrib["Id"]:e.attrib["Target"] for e in ET.fromstring(book.read("xl/worksheets/_rels/sheet1.xml.rels"))}
        sheet=ET.fromstring(book.read("xl/worksheets/sheet1.xml"))
        linked={h.attrib["ref"]:rel[next(v for k,v in h.attrib.items() if k.endswith("}id"))]
                for h in sheet.findall(".//s:hyperlink",NS)}
        for row in sheet.findall(".//s:row",NS):
            cells={}
            for cell in row.findall("s:c",NS):
                v=cell.find("s:v",NS)
                if v is not None:
                    cells[re.sub(r"\d+","",cell.get("r"))]=names[int(v.text)] if cell.get("t")=="s" else v.text
            if cells.get("A","").startswith("L"):
                yield cells["A"],cells.get("B",""),cells.get("C",""),cells.get("D",""),linked.get("D"+row.get("r"),"")


def roi_geometry(annotation):
    values=annotation.split()
    if values[0]=="R":
        return tuple(map(float,values[3:5])),float(values[1]),int(float(values[5])),None
    assert values[0]=="Z" and values[2]=="P"
    points=np.asarray(values[3:],dtype=np.float64).reshape(-1,2)
    t=np.roll(points,-1,axis=0)
    cross=points[:,0]*t[:,1]-t[:,0]*points[:,1]
    area=cross.sum()/2
    centroid=((points+t)*cross[:,None]).sum(axis=0)/(6*area)
    return tuple(centroid.tolist()),float(np.sqrt(abs(area)/np.pi)),int(values[1]),points


def viewer_mapping(data, snapshots, x, y, device):
    """Match anatomy across all shots from one patient with an isotropic XY FOV transform."""
    slices=torch.from_numpy(np.ascontiguousarray(data.transpose(2,1,0)[None])).to(device).float()
    slices=(slices.clamp(-150,250)+150)/400
    shots=torch.from_numpy(np.stack(snapshots)).to(device)
    shots=F.normalize(shots-shots.mean(dim=-1,keepdim=True),dim=-1)
    xx=torch.from_numpy(x.astype(np.float32)-255.5).to(device)
    yy=torch.from_numpy(y.astype(np.float32)-255.5).to(device)

    @torch.inference_mode()
    def evaluate(values):
        p=torch.as_tensor(np.array(values),dtype=torch.float32,device=device)
        s,dx,dy=p[:,0,None,None],p[:,1,None,None],p[:,2,None,None]
        grid=torch.stack(((s*xx+dx)/255.5,(s*yy+dy)/255.5),dim=-1)
        viewed=F.grid_sample(slices.expand(len(p),-1,-1,-1),grid,mode="bilinear",align_corners=True).flatten(2)
        viewed=F.normalize(viewed-viewed.mean(dim=-1,keepdim=True),dim=-1)
        return (viewed@shots.T).cpu().numpy().transpose(0,2,1)

    coarse=[(s,dx,dy) for s in np.arange(0.7,1.41,0.05)
            for dx in range(-72,73,12) for dy in range(-72,73,12)]
    ranked=[]
    for i in range(0,len(coarse),48):
        vals=coarse[i:i+48]
        corr=evaluate(vals).max(axis=-1).mean(axis=-1)
        ranked.extend(zip(corr,vals,strict=True))
    starting=sorted(ranked,reverse=True)[:4]
    solutions=[]
    for _,position in starting:
        objective=lambda p:-float(evaluate([p])[0].max(axis=-1).mean())
        result=minimize(objective,position,method="Powell",bounds=((0.68,1.44),(-90,90),(-90,90)),
                        options={"maxiter":30,"xtol":0.002,"ftol":1e-6})
        solutions.append((float(result.fun),result.x))
    best=min(solutions,key=lambda item:item[0])[1]
    return best,evaluate([best])[0]


def label_case(case, data, ext, archive, rows):
    y,x=np.mgrid[65:444:6,45:480:6]
    snapshots=[]
    specs=[]
    for _,desc,diag,lesion,link in rows:
        if not link:
            continue
        (px,py),radius,viewer,polygon=roi_geometry(desc)
        tif=Image.open(BytesIO(archive.read("TestingScreenShots/"+link))).convert("RGB")
        pix=np.asarray(tif,dtype=np.float32)
        mark=(pix[:,:,0]>pix[:,:,1]+60)&(pix[:,:,0]>pix[:,:,2]+60)
        red_yy,red_xx=np.nonzero(mark)
        assert len(red_yy)>=10
        X0,Y0,scale=205.44,6.45,1.742
        if polygon is None:
            residual=np.abs(np.hypot(red_xx-(X0+scale*px),red_yy-(Y0+scale*py))-scale*radius)
            assert (residual<4.0).sum()>=8,(case,lesion,"ROI overlay")
        else:
            v=np.column_stack((X0+scale*polygon[:,0],Y0+scale*polygon[:,1]))
            tree=cKDTree(v)
            residual=tree.query(np.column_stack((red_xx,red_yy)))[0]
            assert (residual<4.0).sum()>=8,(case,lesion,"polygon overlay")
        gray=np.asarray(tif.convert("L"),dtype=np.float32)
        sampled=map_coordinates(gray,[Y0+scale*y,X0+scale*x],order=1).ravel()
        snapshots.append(sampled.copy())
        specs.append((diag,lesion,link,px,py,radius,viewer,polygon is None))
    if not snapshots:
        return []
    transform, all_corr=viewer_mapping(data,snapshots,x,y,torch.device("cuda"))
    scale,dx,dy=transform
    print(case,"viewer to native",[float(t) for t in transform],flush=True)
    matched=[]
    geometry=nib.load(LD/(case+".nii")).header.get_zooms()
    for (diag,lesion,link,px,py,radius,viewer,is_circle),correlations in zip(specs,all_corr,strict=True):
        zh=np.argsort(correlations)[::-1]
        z=int(zh[0])
        print(case,lesion,"viewer",viewer,"match",[(int(i),ext["instance"][i],round(float(correlations[i]),5)) for i in zh[:4]],flush=True)
        mapped_x=255.5+scale*(px-255.5)+dx
        mapped_y=255.5+scale*(py-255.5)+dy
        matched.append(dict(case=case,alias=case,lesion=lesion,diagnosis=diag,x=float(mapped_x),y=float(mapped_y),radius=float(radius*scale),
                      official_viewer_slice=viewer,z=z,instance=ext["instance"][z],z_mm=ext["z_mm"][z],
                      sx=float(geometry[0]),sy=float(geometry[1]),
                      screenshot=link,ncc=float(correlations[z]),second=float(correlations[zh[1]]),
                      viewer_xy_scale=float(scale),viewer_dx=float(dx),viewer_dy=float(dy),
                      original_type="circle" if is_circle else "polygon_area_equivalent"))
    return matched


def main():
    assert CHALLENGE
    expected=read(ROOT/"admin/protocol.json")["source_label_zip_sha256"]
    assert digest(ARCHIVE)==expected
    with ZipFile(ARCHIVE) as arc:
        rows=list(workbook(arc))
        plan=read(ROOT/"admin/protocol.json")
        overlap=plan["known_overlap"]
        metastasis=sorted({row[0] for row in rows if row[2].startswith("Metastasis") and row[0] not in overlap})
        normal=sorted({row[0] for row in rows if row[2]=="Normal" and row[0] not in overlap})
        first=metastasis[:2]+normal[:1]
        assert set(plan["cases"])==set(first),(metastasis,normal)
        expected=set(first)
        amendment=ROOT/"admin/selection_validation.json"
        if amendment.exists():
            change=read(amendment)
            assert change["replacement"]==metastasis[2]
            expected.remove(change["excluded"])
            expected.add(change["replacement"])
            assert expected==set(change["scored_cases"])
        assert set(HELD_CASES)==expected
        mapped=[]
        for case in HELD_CASES:
            these=[r for r in rows if r[0]==case]
            geo=read(LD/(case+".json"))
            vol=nib.load(LD/(case+".nii"))
            mapped+=label_case(case,np.asanyarray(vol.dataobj),geo,arc,these)
            if any(r[2]=="Normal" for r in these):
                assert not any(r[4] for r in these)
        assert len(mapped)==sum(bool(r[4]) for r in rows if r[0] in HELD_CASES)
        assert min(x["ncc"] for x in mapped)>0.90
        assert min(x["ncc"]-x["second"] for x in mapped)>0.001
        save(ROOT/"admin/reference.csv",mapped)
        dump(ROOT/"admin/reference_sealed.json",{"sha256":digest(ROOT/"admin/reference.csv"),
            "matches":len(mapped),"official_normal":normal[:1],"indeterminate_unscored":sum(r[0] in HELD_CASES and r[2].startswith("Indeterminate") for r in rows)})


if __name__=="__main__":
    main()

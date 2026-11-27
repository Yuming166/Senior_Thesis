"""Read frozen CTs with the existing CLIP-Driven Universal liver/tumor model."""
import argparse
from pathlib import Path
import sys

import nibabel as nib
import numpy as np
from scipy import ndimage

from shared_common import BASE,OUT,cohorts,protocol,read,save,sha,write_rows
from shared_score import geometry,refs,spatial


def components(mask,case,geo,voxel_spacing):
    labels,_=ndimage.label(mask,structure=np.ones((3,3,3),dtype=np.uint8))
    rows=[]
    for i,sl in enumerate(ndimage.find_objects(labels),1):
        a=labels[sl]==i
        layers=np.flatnonzero(a.sum(axis=(0,1))==a.sum(axis=(0,1)).max())
        depth=int(layers[(len(layers)-1)//2])
        x,y=np.nonzero(a[:,:,depth])
        rows.append(dict(case=case,alias=case,candidate=f"{case}-C{i:04d}",x=float(x.mean()+sl[0].start),
              y=float(y.mean()+sl[1].start),z_mm=geo["z_mm"][depth+sl[2].start],
              volume_mm3=float(a.sum()*np.prod(voxel_spacing))))
    return rows


def run(cases,arms):
    protocol()
    source=BASE/"detectors-v1"
    original=source/"code/infer_universal.py"
    code=original.read_text()
    name="dst=root/'runs/clip_universal'/(src.stem+'.nii.gz')"
    assert code.count(name)==1
    network={"__file__":str(original),"__name__":"frozen_universal"}
    exec(compile(code.replace(name,"dst=output"),str(original),"exec"),network)
    network["torch"].set_num_threads(4)
    model=network["load_model"]()
    outputs=[]
    for case in cases:
        for arm in arms:
            a=case=="L229"
            if a and arm=="founddiff":
                from shared_common import locate
                src=locate(case)/"founddiff.nii"
            else:
                src=OUT/"inputs"/arm/(case+".nii")
            if not src.exists():
                continue
            img=src.readlink() if src.is_symlink() else src
            stamp=img.with_suffix(".json")
            src_hash=sha(img)
            assert read(stamp)["sha256"]==src_hash
            out=OUT/"runs"/"independent"/arm/case
            out.mkdir(parents=True,exist_ok=True)
            path=out/"native_mask.nii.gz"
            if not path.exists():
                network["output"]=path
                network["run"](model,src)
            m=nib.load(path)
            ct=nib.load(src)
            assert m.shape==ct.shape and np.allclose(m.affine,ct.affine,atol=1.e-4,rtol=0)
            g=geometry(case,ct,"train" if a else "validation")
            proposals=components(np.asanyarray(m.dataobj)==1,case,g,ct.header.get_zooms())
            save(out/"candidates.json",dict(case=case,arm=arm,input_hash=src_hash,mask_hash=sha(path),candidates=proposals,
              model_sha256=sha(source/"weights/clip_driven_universal_swin_unetr.pth")))
            target,_=refs(case,ct)
            hit=spatial.assignments(proposals,target,[case])
            known={r["lesion"] for r in target if r["diagnosis"]=="Cancer (metastasis)"}
            outputs.append(dict(case=case,arm=arm,metastases_found=len(known&set(hit.values())),
                known_metastases=len(known),unmatched=len(proposals)-len(hit),hit_ids="|".join(sorted(hit.values()))))
            write_rows(OUT/"results"/("independent_"+cases[0]+"_"+cases[-1]+".csv"),outputs)
            print(outputs[-1],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--cases",nargs="+",required=True)
    p.add_argument("--arms",nargs="+",required=True)
    a=p.parse_args()
    run(a.cases,a.arms)

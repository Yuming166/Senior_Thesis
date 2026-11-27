"""Freeze candidates, reuse legacy scoring, and check raw/routine baselines."""
from importlib.util import spec_from_file_location, module_from_spec
from pathlib import Path

import nibabel as nib
import numpy as np

HERE=Path(__file__).resolve().parent
STUDY=HERE.parent
DATA=STUDY.parent
BASE=DATA/"astra-gptimage-feedback-v3/detection"
legacy=DATA/"astra-gptimage-paired-pilot-v1/detection/assess.py"
spec=spec_from_file_location("same_locked_assess",legacy)
v1=module_from_spec(spec)
spec.loader.exec_module(v1)
v1.HERE=HERE
v1.STUDY=STUDY
new_arm="routine_four"
v1.assess(["raw",new_arm,"routine"],"all")
result=v1.read(HERE/"all.json")
prior=v1.read(BASE/"all.json")
assert result["threshold"]==prior["threshold"]
for name in ("raw","routine"):
    assert next(a for a in result["arms"] if a["arm"]==name)==next(a for a in prior["arms"] if a["arm"]==name)
reference=next(r for r in v1.readcsv(DATA/"blind-astra-v1/results/reference.csv") if r["lesion"]=="L143_3")
zz=np.asarray(v1.read(DATA/"detectors-v1/ct/L143.json")["z_mm"])
xc,yc,zc,rad=(float(reference[k]) for k in ("x","y","z_mm","radius"))
depth=max(3.,min(8.,rad*float(reference["sx"])))
indices=np.flatnonzero(abs(zz-zc)<=depth)
x,y=np.ogrid[:512,:512]
circle=(x-xc)**2+(y-yc)**2<=rad**2
vol=nib.load(HERE/new_arm/"native/L143/liver_lesion_probability.nii.gz")
search=np.asarray(vol.dataobj[:,:,indices[0]:indices[-1]+1])[circle]
assert search.size==6597
anchors=v1.readcsv(BASE/"target_cylinder_scores.csv")
for r in anchors:
    r["voxels"]=int(r["voxels"])
anchors.append(dict(arm=new_arm,lesion="L143_3",cylinder_max=float(search.max()),
                    center_score=float(vol.dataobj[int(xc),int(yc),int(np.argmin(abs(zz-zc)))]),voxels=search.size))
v1.save(HERE/"target_cylinder_scores.csv",anchors)

"""Known-location control, not a detection test. See the accompanying CSVs."""
import csv
import json
from pathlib import Path

import nibabel as nib
import numpy as np

out = Path(__file__).resolve().parent
base = out.parent

def read(path):
    with path.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))

def save(name, rows):
    with (out / name).open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def compare():
    marks = read(base / "detectors-full-v1/results/逐病灶_两种剂量.csv")
    original = {x["病灶"]: x for x in read(base / "contrast-audit-v1/results/逐病灶局部对比度.csv")}
    result = []
    for m in marks:
        case, lesion = m["病例"], m["病灶编号"]
        def load(which):
            folder = base / which / "ct"
            return nib.load(folder / (case + ".nii")), json.loads((folder / (case + ".json")).read_text())
        low, meta = load("detectors-v1")
        full, fmeta = load("detectors-full-v1")
        z = meta["instance"].index(int(m["DICOM层号_InstanceNumber"]))
        assert z > 0 and z + 1 < low.shape[-1] and full.shape == low.shape
        assert np.allclose(low.affine, full.affine) and np.allclose(meta["z_mm"], fmeta["z_mm"])
        assert np.isclose(meta["z_mm"][z], float(m["层位置z_mm"]))
        assert np.allclose(np.diff(meta["z_mm"][z-1:z+2]), 2)
        x,y,r = (float(m[k]) for k in ["官方中心x像素","官方中心y像素","标圈半径像素"])
        i,j = (slice(int(np.floor(v-1.5*r)),int(np.ceil(v+1.5*r))+1) for v in (x,y))
        gx,gy = np.ogrid[i,j]
        radius = np.hypot(gx-x,gy-y)
        def contrast(hu):
            return np.median(hu[radius<=.5*r]) - np.median(hu[(radius>=r)&(radius<=1.5*r)])
        stack = np.asarray(low.dataobj[i,j,z-1:z+2], dtype=np.float64)
        raw = contrast(stack[:,:,1])
        ref = contrast(np.asarray(full.dataobj[i,j,z]))
        fusion = contrast(stack @ np.array([.25,.5,.25]))
        check = original[lesion]
        for c,label in [(raw,"低剂量"),(ref,"常规剂量")]:
            assert np.isclose(c, float(check[label+"中心中位HU"])-float(check[label+"周边中位HU"]))
        result.append(dict(病例=case,病灶=lesion,类型=m["官方标注类型"],分组=check["分组"],
                           低剂量中心层有符号对比HU=raw,固定三层融合有符号对比HU=fusion,常规剂量中心层有符号对比HU=ref,
                           单层对参考差的绝对值HU=abs(raw-ref),三层对参考差的绝对值HU=abs(fusion-ref)))
    assert len(result)==len({r["病灶"] for r in result})==31
    save("逐灶对照.csv",result)
    summary=[]
    for group in ["全部","低剂量已检出","仅常规剂量检出","两种剂量均漏"]:
        sub=[r for r in result if group=="全部" or r["分组"]==group]
        a,b=(np.array([r[k] for r in sub]) for k in ["单层对参考差的绝对值HU","三层对参考差的绝对值HU"])
        summary.append(dict(分组=group,病灶数=len(sub),三层更接近=int(sum(b<a)),三层更远=int(sum(b>a)),
                            相同=int(sum(b==a)),单层误差中位数HU=np.median(a),三层误差中位数HU=np.median(b)))
    save("分组结果.csv",summary)
    for row in summary: print(row)

if __name__ == "__main__":
    compare()

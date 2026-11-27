from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from io import BytesIO
import json
import hashlib
from zipfile import ZipFile
import nibabel as nib
import numpy as np
import pydicom

OUT = Path(__file__).resolve().parent
ROOT = OUT.parent.parent
INPUT = ROOT / 'detectors-v1/ct'
MASKS = ROOT / 'feedback-study-v2/whole/organ'

def check(ct_path):
    ct = nib.load(ct_path)
    pat = ct_path.stem
    mask_path = MASKS / (pat + '.nii.gz')
    m = nib.load(mask_path)
    assert ct.shape == m.shape and np.allclose(ct.affine, m.affine, atol=1e-4)
    mask = np.asanyarray(m.dataobj)
    assert mask.min() == 0 and mask.max() == 1 and np.issubdtype(mask.dtype, np.integer)
    raw = np.asanyarray(ct.dataobj)
    ijk_from_dicom = np.linalg.inv(ct.affine) @ np.diag([-1.,-1.,1.,1.])
    spacing = np.array(ct.header.get_zooms(), dtype=float)
    zs = set()
    thicknesses = set()
    with ZipFile(ROOT/'archives/train-quarter.zip') as archive:
        paths = [p for p in archive.namelist() if f'/{pat}/' in p and p.endswith('.IMA')]
        for p in paths:
            d = pydicom.dcmread(BytesIO(archive.read(p)))
            origin = ijk_from_dicom @ [*map(float, d.ImagePositionPatient), 1.]
            z = int(round(origin[2]))
            assert np.allclose(origin[:3], [0,0,z], atol=0.005) and z not in zs
            assert np.allclose(d.ImageOrientationPatient, [1,0,0,0,1,0])
            assert np.allclose(d.PixelSpacing, spacing[1::-1], atol=1e-4)
            values = d.pixel_array.astype(np.float32) * float(d.RescaleSlope) + float(d.RescaleIntercept)
            assert np.array_equal(raw[:,:,z], values.T), (pat,z)
            zs.add(z)
            thicknesses.add(float(d.SliceThickness))
    assert zs == set(range(ct.shape[2]))
    n = int(mask.sum())
    hu = raw[mask.astype(bool)]
    bbox = [[int(np.flatnonzero(mask.any(axis=tuple(j for j in range(3) if j!=i)))[idx]) for idx in [0,-1]] for i in range(3)]
    return dict(patient=pat, checked_slices=len(zs), checked_voxels=int(raw.size), hu_max_abs_difference=0, nominal_slice_thickness_mm=sorted(thicknesses), spacing_mm=spacing.tolist(), native_shape=list(ct.shape), affine=ct.affine.tolist(), organ_volume_ml=round(n*np.prod(spacing)/1000,1), organ_hu_p05_p50_p95=np.percentile(hu,[5,50,95]).tolist(), organ_bbox_xyz=bbox, organ_file_sha256=hashlib.sha256(mask_path.read_bytes()).hexdigest())

if __name__ == '__main__':
    with ProcessPoolExecutor(4) as ex:
        rows=list(ex.map(check,sorted(INPUT.glob('*.nii'))))
    (OUT/'input_verification.json').write_text(json.dumps(rows,indent=2))
    for r in rows: print(r['patient'],r['checked_slices'],r['organ_volume_ml'],r['organ_hu_p05_p50_p95'])

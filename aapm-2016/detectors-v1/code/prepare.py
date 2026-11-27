"""Convert the quarter-dose DICOM series to native-grid RAS NIfTI, preserving slice coordinates."""
import io
import json
import sys
import zipfile
from pathlib import Path

import nibabel as nib
import numpy as np
import pydicom

root = Path(__file__).resolve().parents[1]
with zipfile.ZipFile(root.parent / 'archives/train-quarter.zip') as archive:
    by_case = {}
    for path in archive.namelist():
        if path.endswith('.IMA'):
            by_case.setdefault(path.split('/')[1], []).append(path)
    assert len(by_case) == 10
    for case, paths in sorted(by_case.items()):
        output = root / 'ct' / (case + '.nii')
        if output.exists() and output.with_suffix('.json').exists():
            continue
        records = []
        for path in paths:
            d = pydicom.dcmread(io.BytesIO(archive.read(path)))
            xdir, ydir = np.asarray(d.ImageOrientationPatient, dtype=float).reshape(2, 3)
            normal = np.cross(xdir, ydir)
            origin = np.asarray(d.ImagePositionPatient, dtype=float)
            pixel = np.asarray(d.pixel_array, dtype=np.int32) * float(d.RescaleSlope) + float(d.RescaleIntercept)
            records.append((float(normal @ origin), origin, int(d.InstanceNumber), pixel.T.astype(np.int16)))
        records.sort(key=lambda r: r[0])
        origins = np.array([r[1] for r in records])
        assert np.allclose(np.diff(origins, axis=0), np.diff(origins, axis=0)[0], atol=0.02)
        assert np.allclose(normal, [0, 0, 1], atol=0.001)
        affine = np.eye(4)
        affine[:3, :3] = np.array([xdir * float(d.PixelSpacing[1]), ydir * float(d.PixelSpacing[0]), (origins[-1]-origins[0]) / (len(origins)-1)]).T
        affine[:3, 3] = origins[0]
        affine = np.diag([-1., -1., 1., 1.]) @ affine
        volume = np.stack([r[3] for r in records], axis=2)
        image = nib.Nifti1Image(volume, affine)
        image.header.set_xyzt_units('mm')
        nib.save(image, output)
        output.with_suffix('.json').write_text(json.dumps({'case':case, 'z_mm':origins[:, 2].tolist(), 'instance':[r[2] for r in records]}))
        print(case, volume.shape, flush=True)

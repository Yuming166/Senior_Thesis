"""Load routine-dose HU volumes, validating every slice against the frozen quarter-dose grid."""
import csv
import io
import json
import zipfile
from collections import defaultdict
from pathlib import Path

import nibabel as nib
import numpy as np
import pydicom

root = Path(__file__).resolve().parents[1]
previous = root.parent / 'detectors-v1/ct'

def index(archive):
    cases = defaultdict(list)
    for name in archive.namelist():
        if name.endswith('.IMA'):
            cases[name.split('/')[1]].append(name)
    return cases

def main():
    rows = []
    with zipfile.ZipFile(root.parent/'archives/train-full.zip') as full, zipfile.ZipFile(root.parent/'archives/train-quarter.zip') as low:
        full_cases, low_cases = index(full), index(low)
        assert len(full_cases) == 10 and set(full_cases) == set(low_cases) == {p.stem for p in previous.glob('*.nii')}
        for case in sorted(full_cases):
            geometry = json.loads((previous/f'{case}.json').read_text())
            instances = geometry['instance']
            z_values = np.asarray(geometry['z_mm'])
            low_image = nib.load(previous/f'{case}.nii')
            assert len(instances) == len(set(instances)) == len(full_cases[case]) == len(low_cases[case]) == low_image.shape[-1]
            positions = {instance: k for k, instance in enumerate(instances)}
            volume = np.empty(low_image.shape, dtype=np.int16, order='F')
            low_headers = {}
            for entry in low_cases[case]:
                q = pydicom.dcmread(io.BytesIO(low.read(entry)), stop_before_pixels=True)
                low_headers[int(q.InstanceNumber)] = q
            assert set(low_headers) == set(instances)
            identical = []
            seen = set()
            max_geometry_delta = 0.
            for entry in full_cases[case]:
                d = pydicom.dcmread(io.BytesIO(full.read(entry)))
                instance = int(d.InstanceNumber)
                q = low_headers[instance]
                k = positions[instance]
                assert instance not in seen
                seen.add(instance)
                assert (d.Rows, d.Columns, d.ConvolutionKernel, float(d.SliceThickness)) == (q.Rows, q.Columns, q.ConvolutionKernel, float(q.SliceThickness))
                for key in ['ImagePositionPatient','ImageOrientationPatient','PixelSpacing']:
                    a, b = [np.asarray(getattr(obj,key),dtype=float) for obj in (d,q)]
                    delta = float(np.max(np.abs(a-b)))
                    assert delta < 1e-5, (case,instance,key,delta)
                    max_geometry_delta = max(max_geometry_delta,delta)
                assert abs(float(d.ImagePositionPatient[2])-z_values[k]) < 1e-5
                hu = d.pixel_array.T.astype(np.float32)*float(d.RescaleSlope) + float(d.RescaleIntercept)
                assert np.min(hu) >= -32768 and np.max(hu) <= 32767 and np.array_equal(hu,hu.astype(np.int16))
                volume[:,:,k] = hu
                if np.array_equal(volume[:,:,k], np.asarray(low_image.dataobj[:,:,k])):
                    identical.append(instance)
            assert seen == set(instances) and len(identical) < len(seen)
            out = root/'ct'/f'{case}.nii'
            image = nib.Nifti1Image(volume,low_image.affine,low_image.header.copy())
            nib.save(image,out)
            out.with_suffix('.json').write_text(json.dumps(geometry))
            rows.append(dict(case=case,slices=len(seen),rows=int(d.Rows),columns=int(d.Columns),kernel=d.ConvolutionKernel,thickness_mm=float(d.SliceThickness),z_increment_mm=abs(float(z_values[1]-z_values[0])),max_geometry_delta=max_geometry_delta,identical_pixel_slices=len(identical)))
            print(case,len(seen),flush=True)
    assert sum(r['slices'] for r in rows) == 2378
    with (root/'results/geometry.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)

if __name__ == '__main__':
    main()

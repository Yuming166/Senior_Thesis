"""Measure the two fixed regions exclusively in the actual low-dose reader input."""
import csv
import hashlib
import json
from pathlib import Path

import nibabel as nib
import numpy as np
from PIL import Image

OUT = Path(__file__).resolve().parent
DATA = OUT.parent.parent
SOURCE = DATA / 'astra-gptimage-paired-pilot-v1/inputs'
READER = DATA / 'blind-astra-v1/locked/candidates.csv'
QUARTER = DATA / 'detectors-v1/ct/L143.nii'


def digest(path):
    with path.open('rb') as file:
        return hashlib.file_digest(file, 'sha256').hexdigest()


def main():
    meta = json.loads((SOURCE / 'manifest.json').read_text())
    png = SOURCE / 'low_dose_montage.png'
    assert meta['image_sha256'] == digest(png)
    assert meta['source_sha256'] == digest(QUARTER)
    assert meta['candidate_archive_sha256'] == digest(READER)
    with READER.open(encoding='utf-8-sig', newline='') as file:
        matches = [r for r in csv.DictReader(file) if r['candidate'] == meta['candidate']['id']]
    assert len(matches) == 1
    point = matches[0]
    x, y = int(point['x']), int(point['y'])
    image = nib.load(QUARTER)
    montage = np.asarray(Image.open(png).convert('L'))
    sx, sy = image.header.get_zooms()[:2]
    row, col = np.ogrid[:512, :512]
    dist_mm = np.hypot((col-x)*sx, (row-y)*sy)
    inner = dist_mm <= 5.
    outer = (dist_mm >= 14.) & (dist_mm <= 19.)
    measurements = []
    for tile in meta['panels']:
        x0, y0, x1, y1 = tile['bbox_xyxy']
        gray = montage[y0:y1, x0:x1]
        hu = np.asarray(image.dataobj[:, :, tile['nifti_z']]).T
        expected = np.rint(255*np.clip((hu.astype(np.float64) + 20)/180.,0.,1.)).astype(np.uint8)
        assert np.array_equal(gray, expected)
        ginner, gouter = (float(np.median(gray[mask])) for mask in [inner, outer])
        hinner, houter = (float(np.median(hu[mask])) for mask in [inner, outer])
        measurements.append({'dicom_instance':tile['dicom_instance'], 'nifti_z':tile['nifti_z'],
                             'center_median_gray':ginner, 'surround_median_gray':gouter,
                             'surround_minus_center_gray':gouter-ginner, 'source_center_median_hu':hinner,
                             'source_surround_median_hu':houter, 'source_surround_minus_center_hu':houter-hinner})
    output = {'case':meta['case'],'reader_candidate_id':point['candidate'],'source_only':True,
              'inputs':{str(p):digest(p) for p in (png,QUARTER,READER)},
              'orientation':'512-square native source panel, x=column and y=row, (0,0) at upper left',
              'center_xy_px':[x,y], 'spacing_xy_mm':[float(sx),float(sy)], 'core_radius_mm':5,
              'annulus_radii_mm':[14,19], 'core_pixels':int(inner.sum()), 'annulus_pixels':int(outer.sum()),
              'region_definition':'Same fixed measurement support as the preceding paired pilot. The circular regions describe sampling supports; they are distinct from anatomical contours.',
              'window_hu':meta['window_hu'],'gray_definition':'8-bit display level, range 0 to 255. Contrast is annular median minus core median per plane; no global normalization.',
              'contrast_ratio_target':[0.90,1.10],'per_region_median_tolerance_gray':5,
              'primary_continuous_endpoint':'Per-slice absolute difference from the raw low-dose contrast, in display-derived HU equivalents on the reconstructed native grid, summarized across the four planes. Tabulate the per-plane 8-bit grayscale differences separately.',
              'tolerance_explanation':'Exploratory engineering targets fixed independently of any version-two generated outputs. Each plane retains 90%–110% of its source gray difference. Each region targets its own median within +/-5 display levels (about 3.5 HU equivalent). Contrast in the raw HU images can differ slightly from the displayed target through quantization.',
              'source_measurements':measurements}
    (OUT/'source_measurements.json').write_text(json.dumps(output,indent=2)+'\n')
    with (OUT/'source_measurements.csv').open('w',encoding='utf-8-sig',newline='') as file:
        writer = csv.DictWriter(file,fieldnames=list(measurements[0]))
        writer.writeheader()
        writer.writerows(measurements)


if __name__ == '__main__':
    main()

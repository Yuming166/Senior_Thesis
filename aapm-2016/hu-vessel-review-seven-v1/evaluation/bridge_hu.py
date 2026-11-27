"""After decision lock, sample version intensities at the same prior detector bridge."""
import csv
import json
from pathlib import Path
import nibabel as nib
import numpy as np
from scipy import ndimage

study = Path(__file__).resolve().parents[1]
data = study.parent

def main():
    assert (study / 'blind/decision_lock.json').is_file()
    audit = study / 'pair_audit/旧保护两灶之间断层的肿瘤掩膜体素.csv'
    with audit.open(encoding='utf-8-sig') as handle:
        prior_gap, = [r for r in csv.DictReader(handle) if r['arm'] == 'previous']
    z = int(prior_gap['native_z'])
    previous = data / 'hu-toporeview-seven-v2'
    image = nib.load(previous / 'cad/runs/review/liver_lesions/L291.nii.gz')
    mask = np.asanyarray(image.dataobj) == 1
    bb = ndimage.find_objects(mask.astype('uint8'), max_label=1)[0]
    labels, _ = ndimage.label(mask[bb], structure=np.ones((3, 3, 3)))
    ids = [int(s) for s in prior_gap['overlapping_component_ids'].split('|')]
    roi = np.zeros(mask.shape[:2], dtype=bool)
    roi[bb[:2]] = np.isin(labels[:, :, z - bb[2].start], ids)
    assert roi.sum() == int(prior_gap['tumor_voxels_in_reference_gap']) and roi.any()
    images = {
        '实测低剂量': data / 'detectors-v1/ct/L291.nii',
        '无引导': data / 'hu-agent-paired-v3/generator/L291-baseline.nii.gz',
        '旧保护': data / 'hu-contour-seven-v2/generator/L291-old.nii.gz',
        '轮廓与灰度差保护': data / 'hu-contour-seven-v2/generator/L291-uniform.nii.gz',
        '上轮': previous / 'generator/L291-review.nii.gz',
        '本轮': study / 'generator/L291-review.nii.gz',
    }
    planes = {}
    for arm, path in images.items():
        img = nib.load(path)
        assert img.shape == image.shape and np.allclose(img.affine, image.affine)
        planes[arm] = np.asarray(img.dataobj[:, :, z], dtype=float)
    sites = json.loads((data / 'hu-oracle-seven-v1/sites/sites.json').read_text())['cases']['L291']
    s = next(r for r in sites if r['id'] == 'L291_3')
    dist = ndimage.distance_transform_edt(~roi, sampling=image.header.get_zooms()[:2])
    areas = {'上轮检测器间隔层阳性体素':roi, '其外同层三毫米邻域':(dist > 0) & (dist <= 3)}
    rows = []
    for name, area in areas.items():
        for arm, plane in planes.items():
            values = plane[area]
            delta = (plane - planes['旧保护'])[area]
            rows.append(dict(区域=name, 版本=arm, 原生层=z, 物理位置_mm=prior_gap['z_mm'],
                             相对L291_3中心层=z - s['z'], 体素数=int(area.sum()),
                             平均HU=round(values.mean(), 3), 中位HU=np.median(values),
                             相对旧保护变化体素=int(np.count_nonzero(delta)),
                             相对旧保护最大逐体素绝对差HU=abs(delta).max(),
                             相对旧保护平均绝对差HU=round(abs(delta).mean(), 3)))
    path = study / 'evaluation/同位置实测间隔层HU.csv'
    with path.open('w', encoding='utf-8-sig', newline='') as file:
        w = csv.DictWriter(file, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

if __name__ == '__main__':
    main()

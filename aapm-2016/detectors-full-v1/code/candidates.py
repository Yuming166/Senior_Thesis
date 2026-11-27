"""Use all 26-connected components, one candidate at its maximum-area axial slice."""
import csv
import hashlib
import json
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import ndimage as nd

root = Path(__file__).resolve().parents[1]
tasks = {'liver_lesions': 1, 'liver_vessels': 2, 'clip_universal': 1}

def csvwrite(path, rows, fields):
    with path.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

def components(case, task):
    image = nib.load(root/'ct'/f'{case}.nii')
    out = nib.load(root/'runs'/task/f'{case}.nii.gz')
    assert image.shape == out.shape and np.allclose(image.affine, out.affine, atol=1e-3)
    labels, n = nd.label(np.asanyarray(out.dataobj) == tasks[task], structure=np.ones((3, 3, 3), np.uint8))
    return image, labels

def main(task):
    cases = sorted(p.stem for p in (root/'ct').glob('*.nii'))
    assert len(cases) == 10
    mappings = json.loads((root.parent/'blind-astra-v1/admin/mapping.json').read_text())
    aliases = {d['case']: alias for alias, d in mappings.items()}
    rows = []
    for case in cases:
        image, labels = components(case, task)
        spacing = np.prod(image.header.get_zooms()[:3])
        z_mm = json.loads((root/'ct'/f'{case}.json').read_text())['z_mm']
        for idx, box in enumerate(nd.find_objects(labels), 1):
            mask = labels[box] == idx
            areas = mask.sum(axis=(0, 1))
            best = np.flatnonzero(areas == areas.max())
            k = int(best[(len(best)-1)//2])
            xs, ys = np.nonzero(mask[:, :, k])
            z = box[2].start + k
            rows.append({'case':case, 'alias':aliases[case], 'candidate':f'{case}-{idx}', 'component':idx,
                         'x':float(xs.mean()+box[0].start),'y':float(ys.mean()+box[1].start),
                         'z_mm':z_mm[z], 'volume_mm3':round(float(mask.sum()*spacing),2)})
    out = root/'runs'/task/'candidates.csv'
    csvwrite(out,rows,['case','alias','candidate','component','x','y','z_mm','volume_mm3'])
    out.with_suffix('.sha256').write_text(hashlib.sha256(out.read_bytes()).hexdigest()+'\n')
    print(task,len(rows))
if __name__=='__main__':
    main(sys.argv[1])

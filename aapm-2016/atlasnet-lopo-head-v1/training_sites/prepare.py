"""Map the 31 training exemplars to the native voxel grid without changing test proposals."""
import csv
import hashlib
import io
import json
from datetime import datetime, timezone
from pathlib import Path

import nibabel as nib
import numpy as np


def main():
    here = Path(__file__).resolve().parent
    data = here.parents[1]
    reference = data / 'blind-astra-v1/results/reference.csv'
    metadata = data / 'detectors-v1/ct'
    with reference.open(encoding='utf-8-sig') as stream:
        marks = sorted(csv.DictReader(stream), key=lambda row: row['lesion'])
    assert len(marks) == len({r['lesion'] for r in marks}) == 31
    points = io.StringIO(newline='')
    writer = csv.DictWriter(points, fieldnames=('site_id', 'pid', 'x', 'y', 'z'))
    writer.writeheader()
    for mark in marks:
        pid = mark['case']
        native = nib.load(metadata / f'{pid}.nii')
        positions = json.loads((metadata / f'{pid}.json').read_text())['z_mm']
        indices = np.flatnonzero(np.isclose(positions, float(mark['z_mm']), rtol=0, atol=0.001))
        assert len(indices) == 1
        x, y, z = int(mark['x']), int(mark['y']), int(indices[0])
        assert np.all((0 <= np.array([x, y, z])) & (np.array([x, y, z]) < native.shape))
        assert abs(float((native.affine @ [x, y, z, 1])[2]) - float(mark['z_mm'])) < .001
        writer.writerow(dict(site_id=mark['lesion'], pid=pid, x=x, y=y, z=z))
    path = here/'points.csv'
    content = points.getvalue().encode('utf-8')
    if path.exists():
        assert path.read_bytes() == content
        return
    path.write_bytes(content)
    receipt = dict(
        utc=datetime.now(timezone.utc).isoformat(), rows=len(marks),
        points_sha256=hashlib.sha256(content).hexdigest(),
        source_reference_sha256=hashlib.sha256(reference.read_bytes()).hexdigest(),
        use='Positive crops solely for training folds whose held-out patient is different; never evaluation proposals.'
    )
    (here/'points_lock.json').write_text(json.dumps(receipt, indent=2) + '\n')


if __name__ == '__main__':
    main()

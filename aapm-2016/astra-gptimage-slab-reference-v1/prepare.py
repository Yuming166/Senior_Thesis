"""Create a strictly matched native-HU replacement in the original pilot's four planes."""
from pathlib import Path
import csv
import hashlib
import json
import os

import nibabel as nib
import numpy as np

ROOT = Path(__file__).resolve().parent
BASE = ROOT.parent
CASE = "L143"
LOW = BASE / "detectors-v1/ct" / f"{CASE}.nii"
ROUTINE = BASE / "detectors-full-v1/ct" / f"{CASE}.nii"
TRIAL = BASE / "astra-gptimage-paired-pilot-v1"
RECON = ROOT / "reconstruction/routine_four"
TARGET = RECON / "ct" / f"{CASE}.nii"


def read(path):
    return json.loads(path.read_text())


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def main():
    manifest = read(TRIAL / "inputs/manifest.json")
    assert manifest["case"] == CASE
    low_sha, routine_sha = sha(LOW), sha(ROUTINE)
    assert low_sha == manifest["source_sha256"]
    assert routine_sha == read(BASE/"atlasnet-full-dose-v1/inference/L143/complete.json")["source_sha256"]
    low_geo = read(LOW.with_suffix(".json"))
    assert low_geo == read(ROUTINE.with_suffix(".json"))
    geometry_table = BASE / "detectors-full-v1/results/geometry.csv"
    with geometry_table.open(newline="") as f:
        geometry = next(row for row in csv.DictReader(f) if row["case"] == CASE)
    assert int(geometry["slices"]) == 234 and float(geometry["max_geometry_delta"]) < 1e-5
    ld, rd = nib.load(LOW), nib.load(ROUTINE)
    assert ld.shape == rd.shape == (512,512,234)
    assert np.array_equal(ld.affine, rd.affine)
    assert ld.dataobj.slope == rd.dataobj.slope == 1 and ld.dataobj.inter == rd.dataobj.inter == 0
    start = np.asanyarray(ld.dataobj)
    full = np.asanyarray(rd.dataobj)
    actual = np.array(start, copy=True)
    pairs = {p["dicom_instance"]:p["z_index"] for p in manifest["panels"]}
    assert sorted(pairs) == [128,129,130,131]
    for instance, z in pairs.items():
        assert low_geo["instance"][z] == instance
        actual[:,:,z] = full[:,:,z]
    tmp = TARGET.with_name("prepared.nii")
    nib.save(nib.Nifti1Image(actual,ld.affine,ld.header.copy()), tmp)
    out = nib.load(tmp)
    assert np.array_equal(out.affine, ld.affine)
    changed = []
    for z in range(ld.shape[2]):
        observed = np.asanyarray(out.dataobj[:,:,z])
        expect = full[:,:,z] if z in pairs.values() else start[:,:,z]
        assert np.array_equal(observed, expect)
        if not np.array_equal(observed, start[:,:,z]):
            changed.append(z)
    assert changed == sorted(pairs.values())
    output_sha=sha(tmp)
    if TARGET.exists():
        assert sha(TARGET)==output_sha, "Existing hybrid differs from the verified construction"
        tmp.unlink()
    else:
        os.replace(tmp, TARGET)
    stats = dict(arm_pass=True, case=CASE, method="exact native whole-plane reference replacement",
                 routine_instances=sorted(pairs), nifti_index_by_instance=pairs,
                 unchanged_plane_count=ld.shape[2] - len(pairs), geometry=geometry,
                 ld_sha256=low_sha, routine_sha256=routine_sha, output_sha256=output_sha)
    stage=RECON/"qc.tmp"
    stage.write_text(json.dumps(stats,indent=2)+"\n")
    os.replace(stage,RECON/"qc.json")
    print("Verified four reference planes and 230 bit-identical low-dose planes",flush=True)


if __name__=="__main__":
    main()

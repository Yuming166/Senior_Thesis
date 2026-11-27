"""Build and verify one independent four-plane native-HU hybrid per target."""
import numpy as np
import nibabel as nib

from common import (LOW_CT, ROUTINE_CT, RAW_ATLAS, ROUTINE_ATLAS, REFERENCE, OPPORTUNITIES,
                    RUNS, TARGETS, OFFSETS, digest, load_json, read_csv, save_json)


def read_scan(path, archived):
    assert digest(path) == archived["source_sha256"]
    scan = nib.load(path)
    assert scan.shape[:2] == (512, 512)
    assert scan.dataobj.slope == 1 and scan.dataobj.inter == 0
    return scan


def write_target(ref, ld, routine, low, full, slice_info):
    target = ref["lesion"]
    pid = ref["case"]
    key = int(ref["instance"])
    assert slice_info["z_mm"][slice_info["instance"].index(key)] == float(ref["z_mm"])
    instances = [key + offset for offset in OFFSETS]
    positions = [slice_info["instance"].index(instance) for instance in instances]
    assert np.allclose(np.abs(np.diff([slice_info["z_mm"][z] for z in positions])), 2.0)
    out = RUNS / target / "reconstruction/routine_four"
    (out / "ct").mkdir(parents=True, exist_ok=True)
    volume = out / "ct" / f"{pid}.nii"
    blended = np.array(low, copy=True)
    blended[:,:,positions] = full[:,:,positions]
    stage = volume.with_name("prepared.nii")
    nib.save(nib.Nifti1Image(blended, ld.affine, ld.header.copy()), stage)
    check_image = nib.load(stage)
    assert np.array_equal(check_image.affine, ld.affine)
    assert check_image.dataobj.slope == 1 and check_image.dataobj.inter == 0
    saved = np.asanyarray(check_image.dataobj)
    changed = np.flatnonzero(np.any(saved != low, axis=(0,1))).tolist()
    assert changed == sorted(positions) and np.array_equal(saved[:,:,positions],full[:,:,positions])
    if volume.is_file():
        assert digest(volume) == digest(stage), f"Refusing to replace the existing arm for {target}"
        stage.unlink()
    else:
        stage.replace(volume)
    qc = dict(arm_pass=True, case=pid, target=target, reference_key_instance=key,
              replaced_instances=instances, replaced_z_indices=positions, unchanged_plane_count=ld.shape[2]-4,
              total_planes=ld.shape[2], source_sha256=digest(LOW_CT / f"{pid}.nii"),
              routine_sha256=digest(ROUTINE_CT / f"{pid}.nii"), output_sha256=digest(volume))
    save_json(out / "qc.json", qc)
    print(target, "four exact substituted planes", instances, "unmodified", qc["unchanged_plane_count"], flush=True)


def main():
    chosen = {row["lesion"] for row in read_csv(OPPORTUNITIES)
              if row["reference_type"] == "Cancer (metastasis)" and row["astra_earlier_ld_hit"]=="0"
              and row["atlasnet_lopo_ld_hit"]=="0" and row["atlasnet_lopo_routine_hit"]=="1"}
    assert chosen == set(TARGETS)
    refs = [row for row in read_csv(REFERENCE) if row["lesion"] in chosen]
    geometry = {r["case"]:r for r in read_csv(ROUTINE_CT.parent / "results/geometry.csv")}
    for pid in sorted({r["case"] for r in refs}):
        low_path, full_path = LOW_CT / f"{pid}.nii", ROUTINE_CT / f"{pid}.nii"
        low_info = load_json(low_path.with_suffix(".json"))
        assert low_info == load_json(full_path.with_suffix(".json"))
        paired = geometry[pid]
        assert float(paired["max_geometry_delta"]) < 1e-5
        ld = read_scan(low_path, load_json(RAW_ATLAS/"inference"/pid/"complete.json"))
        routine = read_scan(full_path, load_json(ROUTINE_ATLAS/"inference"/pid/"complete.json"))
        assert ld.shape == routine.shape and ld.shape[2] == int(paired["slices"]) == len(low_info["instance"])
        assert len(set(low_info["instance"])) == ld.shape[2] and np.array_equal(ld.affine, routine.affine)
        low, full = np.asanyarray(ld.dataobj), np.asanyarray(routine.dataobj)
        for ref in (r for r in refs if r["case"]==pid):
            write_target(ref, ld, routine, low, full, low_info)


if __name__ == "__main__":
    main()

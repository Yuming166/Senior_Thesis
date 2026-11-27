"""Produce the prespecified, native-grid mechanism inputs."""
from pathlib import Path
import sys
import numpy as np
import nibabel as nib

ROOT = Path(__file__).resolve().parent
BASE = ROOT.parent
STUDY = BASE / "atlasnet-founddiff-four-v1"
sys.path.insert(0, str(BASE / "atlasnet-interface-recovery-v1"))
from common import GPT, SLABS, THRESHOLD, digest, dump, read, table

ALPHAS = (0.25, 0.50, 0.75)
RADII_MM = (20, 32)
TAPER_MM = 4
ORACLE_TARGETS = {"L291_3", "L506_2"}


def atlas_inputs():
    anchors = read(GPT / "admin/anchors.json")
    plan = {}
    for alias, a in anchors.items():
        for alpha in ALPHAS:
            name = f"mix{round(100 * alpha):02d}"
            plan[f"{alias}/{name}"] = dict(group="A", alias=alias, target=a["target"],
                case=a["case"], arm=name, alpha=alpha, uses_annotation=False, uses_routine=False)
    for alias, a in anchors.items():
        if a["target"] not in ORACLE_TARGETS:
            continue
        for radius in RADII_MM:
            for inside in ("routine", "founddiff"):
                name = f"r{radius}_{inside}_inside"
                plan[f"{alias}/{name}"] = dict(group="B", alias=alias, target=a["target"],
                    case=a["case"], arm=name, radius_mm=radius, taper_mm=TAPER_MM, inside=inside,
                    uses_annotation=True, uses_routine=True)
    assert len(plan) == 20
    return plan


def roi_weight(shape, ref, r):
    x,y,sx,sy = [float(ref[k]) for k in ("x", "y", "sx", "sy")]
    xx, yy = np.ogrid[:shape[0], :shape[1]]
    d = np.hypot((xx - x) * sx, (yy - y) * sy)
    t = np.clip((d - r) / TAPER_MM, 0, 1)
    return ((1 + np.cos(np.pi * t)) / 2).astype(np.float32)


def write_volume(source, original, slab, zs, dest):
    output = original.copy()
    for z, plane in zip(zs, slab, strict=True):
        output[:, :, z] = plane
    dest.parent.mkdir(parents=True, exist_ok=True)
    stage = dest.with_name("writeback.nii")
    image = nib.Nifti1Image(output, source.affine, source.header.copy())
    image.set_data_dtype(np.float32)
    for getter, setter in ((source.get_qform, image.set_qform), (source.get_sform, image.set_sform)):
        affine, code = getter(coded=True)
        setter(affine, int(code))
    nib.save(image, stage)
    verified = nib.load(stage)
    decoded = np.asanyarray(verified.dataobj)
    assert verified.shape == source.shape and np.array_equal(verified.affine, source.affine)
    assert np.isfinite(decoded).all()
    assert set(np.flatnonzero(np.any(decoded != original, axis=(0,1)))) == set(zs)
    stage.replace(dest)


def main():
    plan = atlas_inputs()
    config = ROOT / "admin/protocol.json"
    lock = dict(fixed_before_scoring=True, threshold=THRESHOLD,
                alpha=list(ALPHAS), oracle_radii_mm=list(RADII_MM), taper_mm=TAPER_MM,
                oracle_mask="fixed axial cylinder, cosine taper from r to r+4 mm, repeated on the same four slices",
                settings=plan)
    if config.exists():
        assert read(config) == lock
    else:
        dump(config, lock)
    source_lock = read(STUDY / "admin/volumes_frozen.json")["aliases"]
    jobs = plan.values()
    for alias in sorted(source_lock):
        runs = [row for row in jobs if row["alias"] == alias]
        case, target = runs[0]["case"], runs[0]["target"]
        manifest = read(GPT / "runs" / alias / "inputs/manifest.json")
        raw_path = Path(manifest["source_nifti"])
        assert digest(raw_path) == manifest["source_sha256"]
        qc_path = STUDY / "runs" / alias / "reconstruction/founddiff/qc.json"
        assert digest(qc_path) == source_lock[alias]
        qc = read(qc_path)
        fd_path = Path(qc["volume"])
        assert digest(fd_path) == qc["volume_sha256"]
        raw = nib.load(raw_path)
        f = nib.load(fd_path)
        assert raw.shape == f.shape and np.array_equal(raw.affine, f.affine)
        zs = [p["z_index"] for p in manifest["panels"]]
        instances = [p["dicom_instance"] for p in manifest["panels"]]
        assert zs == qc["native_output_slices"] and instances == qc["dicom_instances"]
        original = np.asarray(raw.dataobj, dtype=np.float32)
        y = [original[:, :, z] for z in zs]
        founddiff = [np.asarray(f.dataobj[:, :, z], dtype=np.float32) for z in zs]
        for item in runs:
            dest = ROOT / "runs" / alias / "reconstruction" / item["arm"] / "ct" / (case + ".nii")
            result = dest.parent.parent / "qc.json"
            if result.exists():
                existing = read(result)
                assert existing["volume_sha256"] == digest(dest)
                continue
            if item["group"] == "A":
                planes = [u + np.float32(item["alpha"]) * (v - u) for u,v in zip(y,founddiff,strict=True)]
                imports = {}
            else:
                control = SLABS / "runs" / target / "reconstruction/routine_four"
                nd_path = control / "ct" / (case + ".nii")
                nd_qc = read(control / "qc.json")
                assert digest(nd_path) == nd_qc["output_sha256"]
                assert nd_qc["replaced_instances"] == instances
                nd = nib.load(nd_path)
                assert nd.shape == raw.shape and np.array_equal(nd.affine, raw.affine)
                regular = [np.asarray(nd.dataobj[:, :, z], dtype=np.float32) for z in zs]
                ref = next(x for x in table(BASE / "blind-astra-v1/results/reference.csv") if x["lesion"] == target)
                mask = roi_weight(raw.shape, ref, item["radius_mm"])
                inside, outside = (regular, founddiff) if item["inside"] == "routine" else (founddiff, regular)
                planes = [np.where(mask == 1, a, np.where(mask == 0, b, mask * a + (1-mask) * b))
                          for a,b in zip(inside,outside,strict=True)]
                imports = {"routine_sha256": nd_qc["output_sha256"], "center_xy": [float(ref["x"]), float(ref["y"])]}
            write_volume(raw, original, planes, zs, dest)
            dump(result, dict(**item, **imports, arm_pass=True, volume=str(dest), volume_sha256=digest(dest),
                              source_sha256=qc["source_sha256"], founddiff_sha256=qc["volume_sha256"],
                              output_z_indices=zs, dicom_instances=instances, changed_planes=4))
            print(alias, item["arm"], "four planes checked", flush=True)


if __name__ == "__main__":
    main()

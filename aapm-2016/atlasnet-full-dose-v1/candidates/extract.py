"""Extract and freeze AtlasNet candidates under the adjacent signed rules."""
import argparse
import csv
import fcntl
import hashlib
import json
import os
import shutil
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import ndimage

HERE = Path(__file__).resolve().parent
DATA = HERE.parent.parent
CT = DATA / "detectors-v1" / "ct"
INFERENCE = HERE.parent / "inference"
DATASET = DATA / "models/AtlasNet-Tumors/nnUnet_resencM_trained_lesion_3_organs/dataset.json"
NEIGHBORHOOD = np.ones((3, 3, 3), bool)
FIELDS = [
    "pid", "rank", "candidate_id", "source", "low_confidence", "peak_kind",
    "score", "x", "y", "z", "lps_x_mm", "lps_y_mm", "lps_z_mm",
    "slice_z_mm", "dicom_instance", "component_voxels", "max_axial_area_voxels",
]


def timestamp():
    return datetime.now(timezone.utc).isoformat()


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def json_bytes(value):
    return (json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode()


def verify_lock(path, lockname):
    expected, member = (HERE / lockname).read_text().split()
    if member != path.name or digest(path) != expected:
        raise ValueError(f"Integrity check failed: {path}")


def atomic_bytes(path, content):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False, prefix=".stage-") as tmp:
        tmp.write(content)
        tmp.flush()
        os.fsync(tmp.fileno())
        tmp_path = Path(tmp.name)
    tmp_path.chmod(0o444)
    os.replace(tmp_path, path)


def component_rows(mask, probability, offset_zyx):
    labels, count = ndimage.label(mask, structure=NEIGHBORHOOD)
    rows = []
    for component_id, box in enumerate(ndimage.find_objects(labels, max_label=count), 1):
        membership = labels[box] == component_id
        dz, dy, dx = np.nonzero(membership)
        areas = np.bincount(dz)
        largest = np.flatnonzero(areas == areas.max())
        iz = largest[(len(largest) - 1) // 2]
        selected = dz == iz
        # np.nonzero traverses local z,y,x in C index order.
        local_origin = np.array([sl.start for sl in box]) + offset_zyx
        z, y, x = local_origin
        rows.append(dict(
            x=float(dx[selected].mean() + x),
            y=float(dy[selected].mean() + y),
            z=int(iz + z),
            score=float(probability[box][membership].max()),
            first=(int(dz[0] + z), int(dy[0] + y), int(dx[0] + x)),
            component_voxels=int(dz.size),
            max_axial_area_voxels=int(areas[iz]),
        ))
    rows.sort(key=lambda r: (-r["score"], r["z"], r["y"], r["x"], r["first"]))
    for row in rows:
        del row["first"]
    return rows


def suppress(eligible, center, offset_zyx, linear):
    """Exclude physical distances <=10 mm, handling general invertible affines."""
    r = 10.0
    center_xyz = np.array([center["x"], center["y"], center["z"]])
    local_xyz = center_xyz - offset_zyx[::-1]
    width = r * np.linalg.norm(np.linalg.inv(linear), axis=1)
    lower = np.maximum(0, np.floor((local_xyz - width)[::-1]).astype(int))
    upper = np.minimum(eligible.shape, np.ceil((local_xyz + width)[::-1]).astype(int) + 1)
    if (lower >= upper).any():
        return
    box = tuple(slice(lo, hi) for lo, hi in zip(lower, upper))
    z, y, x = np.ogrid[box]
    delta = (x - local_xyz[0], y - local_xyz[1], z - local_xyz[2])
    distance_sq = sum(
        (row[0] * delta[0] + row[1] * delta[1] + row[2] * delta[2]) ** 2
        for row in linear
    )
    eligible[box] &= distance_sq > r * r


def residual_rows(liver, hard, probabilities, offset_zyx, linear, hard_rows, k):
    remaining = k - len(hard_rows)
    if remaining <= 0:
        return []
    eligible = liver & ~hard
    masked = np.where(eligible, probabilities, -np.inf)
    maxima = eligible & (masked == ndimage.maximum_filter(
        masked, size=3, mode="constant", cval=-np.inf
    ))
    for row in hard_rows:
        suppress(eligible, row, offset_zyx, linear)

    rows = []
    for _ in range(remaining):
        pool = eligible & maxima
        kind = "original_local_max"
        if not pool.any():
            pool = eligible
            kind = "residual_domain_max"
        if not pool.any():
            raise ValueError("Predicted liver lacks enough distinct eligible sites")
        # C-order is native z,y,x and argmax uses the first voxel in a tie.
        idx = np.argmax(np.where(pool, masked, -np.inf), axis=None)
        loc = np.unravel_index(idx, pool.shape)
        z, y, x = np.asarray(loc) + offset_zyx
        row = dict(x=int(x), y=int(y), z=int(z), score=float(masked[loc]),
                   peak_kind=kind, component_voxels=None, max_axial_area_voxels=None)
        rows.append(row)
        suppress(eligible, row, offset_zyx, linear)
    return rows


def extract_arrays(pid, segment_zyx, probability_zyx, affine, slices, regions, k):
    liver_mask = np.isin(segment_zyx, regions["liver"])
    # Crop to the organ for all remaining neighborhood operations. It contains
    # all official lesion labels, and out-of-liver voxels cannot be peaks.
    box = ndimage.find_objects(liver_mask, max_label=1)[0]
    if box is None:
        raise ValueError(f"{pid} has an empty predicted liver")
    offset = np.array([sl.start for sl in box])
    liver = liver_mask[box]
    hard = np.isin(segment_zyx[box], regions["liver_lesion"])
    prob = probability_zyx[box]
    components = component_rows(hard, prob, offset)
    initial = components[:k]
    fills = residual_rows(liver, hard, prob, offset, affine[:3, :3], initial, k)
    for source, rows in [("hard_component", components), ("residual_peak", fills)]:
        for i, row in enumerate(rows, 1):
            z = row["z"]
            ras = affine @ [row["x"], row["y"], z, 1]
            is_peak = source == "residual_peak"
            row.update(
                pid=pid, rank=(len(initial) if is_peak else 0) + i,
                candidate_id=f"{pid}-{'P' if is_peak else 'H'}{i:04d}",
                source=source, low_confidence=is_peak, peak_kind=row.get("peak_kind", ""),
                lps_x_mm=float(-ras[0]), lps_y_mm=float(-ras[1]), lps_z_mm=float(ras[2]),
                slice_z_mm=float(slices["z_mm"][z]), dicom_instance=int(slices["instance"][z]),
            )
    return initial + fills, components


def input_paths(pid):
    indir = INFERENCE / pid
    return [CT / f"{pid}.nii", CT / f"{pid}.json", DATASET, indir / "segmentation.nii.gz",
            indir / "liver_lesion_probability.nii.gz", indir / "complete.json"]


def check_case(case, cohort_k, check_inputs=False):
    pid = case["pid"]
    primary, hard = case["primary"], case["hard_all"]
    if len(primary) != cohort_k or len({r["candidate_id"] for r in primary}) != cohort_k:
        raise ValueError(f"{pid}: invalid primary count or duplicate ids")
    if primary[:len(hard[:cohort_k])] != hard[:cohort_k]:
        raise ValueError(f"{pid}: hard prefix differs")
    for table in [primary, hard]:
        for rank, row in enumerate(table, 1):
            if set(row) != set(FIELDS) or row["rank"] != rank or row["pid"] != pid:
                raise ValueError(f"{pid}: bad fields/ordering")
    if len({r["candidate_id"] for r in hard}) != len(hard):
        raise ValueError(f"{pid}: duplicate hard component ids")
    if any(r["source"] != "hard_component" for r in hard):
        raise ValueError(f"{pid}: unexpected hard source")
    if any(r["source"] != "residual_peak" for r in primary[len(hard[:cohort_k]):]):
        raise ValueError(f"{pid}: unexpected peak source")
    receipts = case["input_sha256"]
    if set(receipts) != {str(p) for p in input_paths(pid)}:
        raise ValueError(f"{pid}: unexpected inference or patient source")
    if check_inputs:
        for member, expected in receipts.items():
            if digest(Path(member)) != expected:
                raise ValueError(f"Input changed: {member}")
    if case["rules_sha256"] != digest(HERE / "rules.json") or case["code_sha256"] != digest(HERE / "extract.py"):
        raise ValueError(f"{pid}: rule or implementation provenance mismatch")


def freeze_case(pid, k):
    target = HERE / "cases" / pid
    if target.exists():
        return
    ctpath, slicepath, modelpath, segpath, probpath, receipt = input_paths(pid)
    if not receipt.is_file():
        return
    dataset = json.loads(modelpath.read_bytes())
    regions = dataset["labels"]
    if regions["liver"] != list(range(14, 32)) or regions["liver_lesion"] != list(range(23, 32)):
        raise ValueError("Unexpected model label mapping")
    if dataset["regions_class_order"][-1] != 23:
        raise ValueError("Unexpected model output ordering")
    ct = nib.load(ctpath)
    seg, prob = nib.load(segpath), nib.load(probpath)
    if len(ct.shape) != 3 or not all(
        image.shape == ct.shape and np.allclose(image.affine, ct.affine, rtol=0, atol=5e-4)
        for image in (seg, prob)
    ):
        raise ValueError(f"{pid}: incompatible native grid")
    slices = json.loads(slicepath.read_bytes())
    if slices["case"] != pid or any(len(slices[key]) != ct.shape[2] for key in ["z_mm", "instance"]):
        raise ValueError(f"{pid}: incompatible slice metadata")
    seg_array = np.asanyarray(seg.dataobj).T
    p_array = np.asanyarray(prob.dataobj).T
    if not np.issubdtype(seg_array.dtype, np.integer):
        raise ValueError(f"{pid}: expected integer official segmentation")
    if not np.isfinite(p_array).all() or p_array.min() < 0 or p_array.max() > 1:
        raise ValueError(f"{pid}: invalid liver_lesion probabilities")
    primary, hard = extract_arrays(pid, seg_array, p_array, ct.affine, slices, regions, k)
    record = {
        "pid": pid, "frozen_utc": timestamp(), "primary": primary, "hard_all": hard,
        "rules_sha256": digest(HERE / "rules.json"), "code_sha256": digest(HERE / "extract.py"),
        "native_shape_xyz": ct.shape,
        "native_affine_ras_mm": ct.affine.tolist(),
        "input_sha256": {str(p): digest(p) for p in input_paths(pid)},
    }
    check_case(record, k)
    stage = Path(tempfile.mkdtemp(dir=target.parent, prefix=f".{pid}-"))
    try:
        atomic_bytes(stage / "candidates.json", json_bytes(record))
        os.rename(stage, target)
    finally:
        if stage.exists():
            shutil.rmtree(stage)
    print(f"{record['frozen_utc']} {pid} case frozen; hard={len(hard)}, primary={len(primary)}", flush=True)


def csv_content(rows):
    import io
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=FIELDS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode()


def freeze_cohort(cohort, k):
    event = HERE / "frozen.json"
    if event.exists():
        return
    case_files = [HERE / "cases" / pid / "candidates.json" for pid in cohort]
    records = [json.loads(p.read_bytes()) for p in case_files]
    for pid, record in zip(cohort, records):
        if record["pid"] != pid:
            raise ValueError("Case identifier mismatch")
        check_case(record, k, check_inputs=True)
    for name, field in [("primary.csv", "primary"), ("hard_all.csv", "hard_all")]:
        rows = [r for rec in records for r in rec[field]]
        atomic_bytes(HERE / name, csv_content(rows))
    members = [HERE / name for name in ["primary.csv", "hard_all.csv", "rules.json",
                                         "rules.sha256", "extract.py", "code.sha256"]] + case_files
    content = {"frozen_utc": timestamp(), "sha256_algorithm": "sha256", "cohort": cohort,
               "primary_k": k, "primary_rows": sum(len(rec["primary"]) for rec in records),
               "hard_rows": sum(len(rec["hard_all"]) for rec in records),
               "files": {str(p.relative_to(HERE)): digest(p) for p in members}}
    atomic_bytes(event, json_bytes(content))
    print(f"{content['frozen_utc']} cohort frozen; manifest SHA-256 {digest(event)}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--watch", action="store_true")
    args = parser.parse_args()
    verify_lock(HERE / "rules.json", "rules.sha256")
    verify_lock(HERE / "extract.py", "code.sha256")
    rules = json.loads((HERE / "rules.json").read_bytes())
    cohort, k = rules["cohort"], rules["primary_k"]
    (HERE / "cases").mkdir(exist_ok=True)
    # The mutable writer state is protected by a lock on the directory inode.
    directory_fd = os.open(HERE, os.O_RDONLY)
    try:
        fcntl.flock(directory_fd, fcntl.LOCK_EX)
        while not (HERE / "frozen.json").exists():
            for pid in cohort:
                freeze_case(pid, k)
            if all((HERE / "cases" / pid / "candidates.json").exists() for pid in cohort):
                freeze_cohort(cohort, k)
            if (HERE / "frozen.json").exists() or not args.watch:
                break
            time.sleep(4)
    finally:
        os.close(directory_fd)


if __name__ == "__main__":
    main()

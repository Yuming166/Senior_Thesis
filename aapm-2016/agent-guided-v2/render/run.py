"""Render the middle five planes from seven anonymous low-dose planes."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
PILOT_CODE = STUDY.parent / "agent-guided-real-pilot-v1/render/run.py"
spec = importlib.util.spec_from_file_location("paired_sampler_v1", PILOT_CODE)
pilot = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pilot)
strong = pilot.strong
CHECKPOINT = pilot.MODEL_DIR / "strong_fold0.pt"
PLANES = pilot.PLANES
CASES = tuple(f"U{i}" for i in range(1, 5))
VARIANTS = ("single", "multi_strong", "multi_review")
# The V1 sampler obtains both taper maps and HU limits from its action table.
# This is a private module instance; no files in the previous study are changed.
pilot.ACTIONS = {"protect": (0.35, 8.0), "weak": (0.50, 12.0)}
LOCK = HERE / "method-lock.json"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def lock_contents():
    checkpoint = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
    train = [str(value) for value in checkpoint["train"]]
    held = [str(value) for value in checkpoint["held"]]
    if len(set(train)) != len(train) or set(held) & set(train):
        raise ValueError("Unexpected training split in checkpoint")
    return {
        "actions_fraction_cap_hu": pilot.ACTIONS,
        "last_two_steps_strength": [0.5, 1.0],
        "overlap": "maximum active bounded displacement at each voxel",
        "noise_salt": pilot.SALT,
        "sampler_alpha": strong.TIMES,
        "output_planes_relative_to_middle": PLANES,
        "variants": ("baseline", *VARIANTS),
        "checkpoint": CHECKPOINT.name,
        "checkpoint_sha256": pilot.file_hash(CHECKPOINT),
        "checkpoint_training_count": len(train),
        "checkpoint_training_id_sha256": sorted(sha(c.encode()) for c in train),
        "checkpoint_held_count": len(held),
        "training_steps": int(checkpoint["steps"]),
        "model_code_sha256": pilot.file_hash(pilot.MODEL_DIR / "strong.py"),
        "train_code_sha256": pilot.file_hash(pilot.MODEL_DIR / "train.py"),
        "sampler_code_sha256": pilot.file_hash(PILOT_CODE),
        "v2_code_sha256": pilot.file_hash(Path(__file__)),
        "method_text_sha256": pilot.file_hash(HERE / "method.txt"),
    }


def require_locked_method(create=False):
    data = json.dumps(lock_contents(), ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    if create and not LOCK.exists():
        with LOCK.open("x") as f:
            f.write(data)
    if not LOCK.is_file() or LOCK.read_text() != data:
        raise ValueError("Method or model differs from the prospective lock")
    return pilot.file_hash(LOCK)


def load_model(device):
    weights = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)["weights"]
    model = strong.Net()
    model.load_state_dict(weights)
    return model.to(device=device, memory_format=torch.channels_last).eval()


def read_input(alias):
    path = STUDY / "model_input" / f"{alias}.npz"
    with np.load(path, allow_pickle=False) as data:
        low = np.asarray(data["low"])
        xy = np.asarray(data["spacing_xy"], dtype=np.float64)
        geometry = {}
        for key in ("z_positions_mm", "z_mm", "slice_positions_mm", "z_positions", "source_z_mm"):
            if key in data:
                positions = np.asarray(data[key], dtype=np.float64)
                if positions.shape != (7,) or not np.isfinite(positions).all():
                    raise ValueError(f"Invalid {key} in {alias}")
                signed_dz = np.diff(positions)
                if not (np.all(signed_dz > 0) or np.all(signed_dz < 0)):
                    raise ValueError(f"Axial positions are not strictly ordered in {alias}")
                geometry["z_positions_mm"] = positions.tolist()
                geometry["consecutive_slice_separations_mm"] = np.abs(signed_dz).tolist()
                break
        for key in ("spacing_z_mm", "spacing_z", "slice_spacing_mm", "dz_mm", "dz"):
            if key in data:
                spacing = np.asarray(data[key], dtype=np.float64)
                if spacing.size not in (1, 6) or not np.isfinite(spacing).all() or np.any(spacing <= 0):
                    raise ValueError(f"Invalid {key} in {alias}")
                geometry["reported_spacing_z_mm"] = spacing.ravel().tolist()
                break
    if low.shape != (7, 512, 512) or low.dtype.kind not in "ifu" or not np.isfinite(low).all():
        raise ValueError(f"Expected seven finite 512x512 planes for {alias}")
    if xy.shape != (2,) or not np.isfinite(xy).all() or np.any(xy <= 0):
        raise ValueError(f"Invalid pixel spacing in {alias}")
    geometry["pixel_spacing_x_y_mm"] = xy.tolist()
    geometry["z_geometry_supplied"] = any(k in geometry for k in ("z_positions_mm", "reported_spacing_z_mm"))
    return low.astype(np.float32), geometry, pilot.file_hash(path)


def load_controls():
    path = STUDY / "locked/control.json"
    content = path.read_bytes()
    cases = json.loads(content)["cases"]
    if set(cases) != set(CASES):
        raise ValueError("Expected the four anonymous case keys")
    for alias, variants in cases.items():
        if set(variants) != set(VARIANTS):
            raise ValueError(f"Invalid variant keys for {alias}")
        for name, instructions in variants.items():
            if not isinstance(instructions, list):
                raise ValueError(f"Invalid instructions for {alias}/{name}")
            for record in instructions:
                if record["action"] not in pilot.ACTIONS or (
                    name == "multi_strong" and record["action"] != "protect"
                ):
                    raise ValueError(f"Invalid action for {alias}/{name}")
                planes = record["planes"]
                if not isinstance(planes, list) or not planes or any(type(p) is not int or p not in PLANES for p in planes):
                    raise ValueError(f"Invalid list of planes for {alias}/{name}")
    return cases, sha(content)


def save_output(path, value):
    if not path.exists():
        pilot.save_array(path, value)
    saved = np.load(path, allow_pickle=False)
    if saved.dtype != value.dtype or saved.shape != value.shape or saved.tobytes() != value.tobytes():
        raise ValueError(f"Existing render is not reproducible: {path.name}")
    return pilot.file_hash(path)


@torch.inference_mode()
def render(alias, stage, controls, control_hash, method_hash, model, device):
    low, geometry, input_hash = read_input(alias)
    stages = ("baseline",) if stage == "baseline" else VARIANTS
    arrays = {key: [] for key in stages}
    checks = {key: [] for key in stages}
    baseline_path = HERE / f"{alias}-baseline.npy"
    baseline = None if stage == "baseline" else np.load(baseline_path, allow_pickle=False)
    if baseline is not None and (baseline.shape != (5,512,512) or baseline.dtype != np.float32):
        raise ValueError("Invalid stored baseline")
    zero = torch.zeros((1, 1, 512, 512), device=device)
    zero_maps = dict.fromkeys(pilot.ACTIONS, zero)
    for i, plane in enumerate(PLANES):
        q = pilot.model_input(low[i:i + 3][None], device)
        noise, seed = pilot.noise_for(alias, plane, device)
        base = strong.synth(model, q, noise)
        standard = pilot.display_hu(base)
        if not np.isfinite(standard).all():
            raise ValueError(f"Nonfinite baseline at {alias}/{plane}")
        common = {"relative_plane": plane, "seed": seed}
        if stage == "baseline":
            empty, raw_empty, _, _ = pilot.guided_estimate(model, q, noise, zero_maps, base)
            for tensor in (empty, raw_empty):
                if not torch.equal(tensor.view(torch.int32), base.view(torch.int32)):
                    raise ValueError("Empty guided sampler differs from baseline")
            arrays["baseline"].append(standard)
            checks["baseline"].append({**common, "empty_raw_and_final_bitwise_identical": True})
            continue
        if standard.tobytes() != baseline[i].tobytes():
            raise ValueError(f"Regenerated baseline differs for {alias}/{plane}")
        for name in VARIANTS:
            footprints = pilot.maps_for(controls[name], plane, *geometry["pixel_spacing_x_y_mm"])
            weights = {key: pilot.model_input(arr[None, None], device) for key, arr in footprints.items()}
            result, _, allowed, _ = pilot.guided_estimate(model, q, noise, weights, base)
            guided = pilot.display_hu(result)
            support = np.maximum(*footprints.values()) > 0
            qc = pilot.evaluate_plane(standard, guided, low[i + 1], pilot.display_hu(allowed), support)
            if guided[~support].tobytes() != standard[~support].tobytes():
                raise ValueError("Bitwise mismatch outside support")
            arrays[name].append(guided)
            checks[name].append({**common, **qc, "off_support_bitwise_identical": True})
    for name in stages:
        output_path = HERE / f"{alias}-{name}.npy"
        output_hash = save_output(output_path, np.stack(arrays[name]))
        qc = {
            "alias": alias, "variant": name, "input_sha256": input_hash,
            "output_sha256": output_hash, "control_sha256": control_hash,
            "method_lock_sha256": method_hash, "geometry": geometry,
            "planes": checks[name], "device": str(device),
            "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
            "torch": str(torch.__version__), "cudnn": torch.backends.cudnn.version(),
        }
        pilot.save_json(HERE / f"{alias}-{name}-qc.json", qc)
        print(f"{alias} {name} {output_hash}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("lock-method", "baseline", "guided", "verify"))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--case", nargs="+", choices=CASES, default=CASES)
    args = parser.parse_args()
    method_hash = require_locked_method(create=args.stage == "lock-method")
    if args.stage == "lock-method":
        print(f"Method locked {method_hash}", flush=True)
        return
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    device = torch.device(args.device)
    model = load_model(device)
    if args.stage == "verify":
        required = [HERE / f"{case}-{stage}.npy" for case in args.case for stage in ("baseline", *VARIANTS)]
        if not all(p.exists() for p in required):
            raise FileNotFoundError("Verification requires every selected render to already exist")
    controls, control_hash = ({}, None) if args.stage == "baseline" else load_controls()
    for alias in args.case:
        for stage in (("baseline", "guided") if args.stage == "verify" else (args.stage,)):
            render(alias, stage, controls.get(alias), control_hash if stage == "guided" else None,
                   method_hash, model, device)
    if args.stage == "verify":
        report = {p.name: pilot.file_hash(p) for p in required}
        pilot.save_json(HERE / ("verification-" + "-".join(args.case) + ".json"), {
            "complete_independent_rerender_bitwise_identical": True, "sha256": report,
            "method_lock_sha256": method_hash, "control_sha256": control_hash,
        })


if __name__ == "__main__":
    main()

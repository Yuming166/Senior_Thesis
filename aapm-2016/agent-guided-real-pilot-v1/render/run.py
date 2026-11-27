"""Generate paired native-HU images from image-only input and locked reader instructions."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
import zlib

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
MODEL_DIR = STUDY.parent / "feedback-study-v2/model"
sys.path.insert(0, str(MODEL_DIR))
import strong

SALT = "loc-evidence-v2-paired-primary-1"
PLANES = (-2, -1, 0, 1, 2)
ACTIONS = {"protect": (0.35, 8.0), "hold": (0.80, 20.0)}


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_array(path, array):
    with path.with_suffix(".partial").open("wb") as writer:
        np.save(writer, array, allow_pickle=False)
    path.with_suffix(".partial").replace(path)


def save_json(path, data):
    tmp = path.with_suffix(".partial")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False, ensure_ascii=False) + "\n")
    tmp.replace(path)


def maps_for(instructions, plane, sx, sy):
    """Independent tapered supports for the two actions, in display y,x order."""
    yy, xx = np.ogrid[:512, :512]
    maps = {action: np.zeros((512, 512), dtype=np.float32) for action in ACTIONS}
    for record in instructions:
        x, y, radius = (float(record[key]) for key in ("x", "y", "radius_mm"))
        action = record["action"]
        planes = record["planes"]
        if not (math.isfinite(x) and 0 <= x < 512 and math.isfinite(y) and 0 <= y < 512
                and math.isfinite(radius) and radius > 0 and action in ACTIONS
                and isinstance(planes, list) and all(isinstance(i, int) and i in PLANES for i in planes)):
            raise ValueError(f"Invalid control record: {record}")
        if plane in planes:
            dist = np.hypot((xx - x)*sx, (yy - y)*sy) / radius
            taper = 0.5 * (1 + np.cos(np.pi * np.clip(2*dist - 1, 0, 1)))
            taper[dist >= 1] = 0
            np.maximum(maps[action], taper.astype(np.float32), out=maps[action])
    return maps


def bounded_distance(residual, maps):
    distances = [torch.minimum(fraction * residual.abs(), torch.full_like(residual, cap)) * maps[action]
                 for action, (fraction, cap) in ACTIONS.items()]
    return torch.maximum(*distances)


def model_input(image, dev):
    return torch.from_numpy(image.swapaxes(-2, -1).copy()).to(dev)


def display_hu(image):
    return image[0, 0].float().cpu().numpy().T.copy()


def noise_for(alias, plane, dev):
    element = f"{alias}/plane{plane:+d}::{SALT}"
    seed = zlib.crc32(element.encode("utf-8"))
    rng = np.random.default_rng(seed)
    noise = rng.standard_normal((1, 1, 512, 512)).astype(np.float32)
    return torch.from_numpy(noise).to(dev), seed


@torch.inference_mode()
def guided_estimate(model, q, noise, maps, baseline):
    measured = q[:, 1:2]
    with torch.autocast(device_type=q.device.type, dtype=torch.float16, enabled=q.device.type == "cuda"):
        mean, context = model.cond(q)
        paired_m = torch.cat((mean, mean))
        paired_ctx = torch.cat((context, context))
        latent = torch.cat((noise, -noise))
        core = measured + 50 * mean

        def hu(clean):
            return core + 25 * (clean[:1] + clean[1:]) * .5

        for i, level in enumerate(strong.TIMES):
            a = torch.full((2, 1, 1, 1), level, device=q.device)
            clean = model.pred(latent, paired_ctx, paired_m, a)
            if i == len(strong.TIMES) - 1:
                last_prediction = hu(clean)
            if i >= len(strong.TIMES) - 2:
                gap = measured - hu(clean)
                shrink = gap.sign() * bounded_distance(gap, maps)
                strength = 0.5 if i == len(strong.TIMES)-2 else 1.0
                clean = clean + (strength / 25.0) * shrink
            if i + 1 < len(strong.TIMES):
                following = strong.TIMES[i+1]
                latent = following**.5 * clean + (1-following)**.5 * (latent-level**.5*clean)/(1-level)**.5

        raw = hu(clean)
        source_gap = measured - baseline
        signed = (raw-baseline) * source_gap.sign()
        allowed = bounded_distance(source_gap, maps)
        result = baseline + source_gap.sign() * torch.minimum(signed.clamp_min(0), allowed)
    return result, raw, allowed, last_prediction


def evaluate_plane(standard, guided, low, allowed, support):
    d = guided.astype(np.float64) - standard
    low_gap = low.astype(np.float64) - standard
    off = ~support
    tolerance = 0.0003
    qc = {
        "reviewed_pixels": int(support.sum()),
        "changed_pixels": int(np.count_nonzero(d)),
        "max_absolute_delta_hu": float(np.max(np.abs(d))),
        "off_support_changed_pixels": int(np.count_nonzero(d[off])),
        "max_off_support_delta_hu": float(np.abs(d[off]).max(initial=0)),
        "max_bound_overshoot_hu": float(np.maximum(np.abs(d) - allowed, 0).max()),
        "pixels_moving_away_or_past_source": int(np.count_nonzero(
            (d * np.sign(low_gap) < -tolerance) | (np.abs(d) > np.abs(low_gap) + tolerance))),
        "mean_absolute_delta_hu_on_support": float(np.mean(np.abs(d[support]))) if np.any(support) else None,
    }
    assert np.isfinite(guided).all() and qc["off_support_changed_pixels"] == 0
    assert qc["max_bound_overshoot_hu"] < tolerance and qc["pixels_moving_away_or_past_source"] == 0
    return qc


@torch.inference_mode()
def render(alias, instructions, stage, device, control_hash):
    path = STUDY / "input" / f"{alias}.npz"
    with np.load(path, allow_pickle=False) as archive:
        low = archive["low"]
        case = str(archive["case"].item())
        sx, sy = float(archive["sx"]), float(archive["sy"])
    assert low.shape == (7, 512, 512) and low.dtype == np.float32 and np.isfinite(low).all()
    assert sx > 0 and sy > 0
    fold = 1 - strong.CASES.index(case) % 2
    model = strong.load_for(case, device)
    ckpath = MODEL_DIR / f"strong_fold{fold}.pt"
    baseline_path = HERE / f"{alias}-standard.npy"
    archive_baseline = None if stage == "standard" else np.load(baseline_path, allow_pickle=False)
    zero = torch.zeros((1, 1, 512, 512), device=device)
    outputs = []
    planes_qc = []
    for i, plane in enumerate(PLANES):
        q = model_input(low[i:i+3][None], device)
        noise, seed = noise_for(alias, plane, device)
        base = strong.synth(model, q, noise)
        standard = display_hu(base)
        assert np.isfinite(standard).all()
        plane_qc = {"relative_plane": plane, "seed": seed}
        if stage == "standard":
            # Compare raw iteration (before its final spatial limit) with the original strong.synth.
            _, raw, _, _ = guided_estimate(model, q, noise, dict.fromkeys(ACTIONS, zero), base)
            difference = (raw - base).abs().max().item()
            assert difference == 0, (alias, plane, difference)
            plane_qc["raw_zero_control_max_difference_from_frozen_sampler_hu"] = difference
            plane_qc["min_hu"] = float(standard.min())
            plane_qc["max_hu"] = float(standard.max())
            plane_qc["mae_to_low_hu"] = float(np.mean(np.abs(standard - low[i+1]), dtype=np.float64))
            outputs.append(standard)
        else:
            assert np.array_equal(standard, archive_baseline[i]), "Standard render differs from independently saved baseline"
            footprints = maps_for(instructions, plane, sx, sy)
            weights = {key: model_input(arr[None, None], device) for key, arr in footprints.items()}
            result, _, allowed, last = guided_estimate(model, q, noise, weights, base)
            guided = display_hu(result)
            support = np.maximum(*footprints.values()) > 0
            plane_qc.update(evaluate_plane(standard, guided, low[i+1], display_hu(allowed), support))
            preceding_step_effect = np.abs(display_hu(last) - standard)
            plane_qc["final_model_prediction_delta_before_direct_final_control_max_hu"] = float(preceding_step_effect.max())
            plane_qc["final_model_prediction_changed_pixels_before_direct_final_control"] = int(np.count_nonzero(preceding_step_effect))
            outputs.append(guided)
        planes_qc.append(plane_qc)
    result_path = HERE / f"{alias}-{stage}.npy"
    save_array(result_path, np.stack(outputs))
    qc = {
        "alias": alias, "stage": stage, "planes": planes_qc, "input_sha256": file_hash(path),
        "model_source_sha256": file_hash(MODEL_DIR / "strong.py"),
        "checkpoint_sha256": file_hash(ckpath), "held_out_checkpoint": ckpath.name,
        "sampler_alpha": list(strong.TIMES), "pixel_spacing_x_y_mm": [sx, sy],
        "output_sha256": file_hash(result_path), "instructions_sha256": control_hash,
        "code_sha256": file_hash(Path(__file__)), "device": str(device), "torch": torch.__version__,
    }
    save_json(HERE / f"{alias}-{stage}-qc.json", qc)
    print(f"{alias} {stage} {result_path.name} {qc['output_sha256']}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["standard", "guided"])
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    device = torch.device(args.device)
    cases = {"A": [], "B": []}
    control_hash = None
    if args.stage == "guided":
        controls = (STUDY / "control.json").read_bytes()
        cases = json.loads(controls)["cases"]
        assert set(cases) == {"A", "B"} and all(isinstance(v, list) for v in cases.values())
        control_hash = hashlib.sha256(controls).hexdigest()
    for alias in ("A", "B"):
        render(alias, cases[alias], args.stage, device, control_hash)


if __name__ == "__main__":
    main()

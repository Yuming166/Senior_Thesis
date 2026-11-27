"""Published FoundDiff EMA, with four-plane native-HU writeback and source checks."""
from pathlib import Path
from unittest.mock import patch
import argparse
import sys

import nibabel as nib
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
BASE = ROOT.parent
WEIGHTS = BASE / "models/FoundDiff"
GPT = BASE / "astra-gptimage-four-blind-v1"
REUSE = BASE / "atlasnet-interface-recovery-v1"
sys.path.insert(0, str(REUSE))
from common import digest, dump, read

for folder in ("upstream", "clip-src", "deps", "kernels"):
    sys.path.insert(0, str(WEIGHTS / folder))

SEED = 10
MIN_HU = -1000.0
MAX_HU = 2000.0
SAMPLE_STEPS = 2
CHECKPOINT = WEIGHTS / "model-400.ema.pt"
RECEIPT = WEIGHTS / "model-400.ema.provenance.json"


class UnusedTrainingLoss(torch.nn.Module):
    def forward(self, *args, **kwargs):
        raise RuntimeError("Training-only LPIPS was called during inference")


def build(device):
    from src import DACLIP, DADiff, model_clipiqa
    receipt = read(RECEIPT)
    assert digest(CHECKPOINT) == receipt["ema_state_sha256"]
    state = torch.load(CHECKPOINT, map_location="cpu", weights_only=True, mmap=True)

    def subtree(prefix):
        return {key.removeprefix(prefix): tensor for key, tensor in state.items() if key.startswith(prefix)}

    unet = "model.unet0."
    encoder = subtree(unet + "dose_encoder.")

    def outer_clip(name, device):
        assert (name, device) == ("RN50", "cpu")
        return model_clipiqa.build_model(subtree(unet + "clip_model.")).float()

    def inner_clip(name, device):
        assert (name, device) == ("RN50", "cpu")
        return DACLIP.build_model(subtree(unet + "dose_encoder.clip_model.")).float()

    def offline_dose_state(path, map_location):
        assert (path, map_location) == ("Dose-CLIP.pth", "cpu")
        return encoder

    def dose_model(model_type):
        dose = DACLIP.CLIPIQA(model_type=model_type, pretrained=False)
        # The pretrained initializer replaces the two rows with one shared context.
        dose.prompt_learner.ctx = torch.nn.Parameter(torch.empty_like(encoder["prompt_learner.ctx"]))
        return dose

    with (patch.object(DADiff, "load", outer_clip), patch.object(DACLIP, "load", inner_clip),
          patch.object(DADiff, "CLIPIQA", dose_model), patch.object(torch, "load", offline_dose_state)):
        network = DADiff.UnetRes(dim=64, dim_mults=(1, 2, 4, 8), num_unet=1, condition=True,
                                 input_condition=False, objective="pred_res", test_res_or_noise="res")

    with patch.object(DADiff.lpips, "LPIPS", lambda **kwargs: UnusedTrainingLoss()):
        model = DADiff.ResidualDiffusion(
            network, image_size=512, timesteps=1000, sampling_timesteps=SAMPLE_STEPS,
            objective="pred_res", loss_type="l2", condition=True, sum_scale=0.01,
            input_condition=False, input_condition_mask=False, test_res_or_noise="res",
        )

    inference_state = {key: value for key, value in state.items() if not key.startswith("perceploss.")}
    assert len(inference_state) < len(state)
    model.load_state_dict(inference_state, strict=True)
    model = model.eval().to(device)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    return model, receipt


def save_nifti(source, original, outputs, path):
    data = original.copy()
    for z, values in outputs.items():
        data[:, :, z] = values
    stage = path.with_name("writeback.nii")
    image = nib.Nifti1Image(data, source.affine, source.header.copy())
    image.set_data_dtype(np.float32)
    for getter, setter in ((source.get_qform, image.set_qform), (source.get_sform, image.set_sform)):
        affine, code = getter(coded=True)
        setter(affine, int(code))
    nib.save(image, stage)
    verified = nib.load(stage)
    actual = np.asanyarray(verified.dataobj)
    assert verified.shape == source.shape and np.array_equal(verified.affine, source.affine)
    changed = set(np.flatnonzero(np.any(actual != original, axis=(0, 1))))
    assert changed == set(outputs)
    assert all(np.array_equal(actual[:, :, z], values) for z, values in outputs.items())
    stage.replace(path)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check-load", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    device = torch.device("cpu" if args.check_load else "cuda")
    torch.manual_seed(SEED)
    model, weights = build(device)
    print(f"Strict inference-state load passed on {device}", flush=True)
    if args.check_load:
        return
    manifests = read(GPT / "admin/generation_inputs_frozen.json")
    aliases = {}
    for manifest in sorted((GPT / "runs").glob("*/inputs/manifest.json")):
        alias = manifest.parents[1].name
        assert digest(manifest) == manifests[str(manifest.relative_to(GPT))]
        meta = read(manifest)
        source_file = Path(meta["source_nifti"])
        source = nib.load(source_file)
        source_hash = digest(source_file)
        assert source_hash == meta["source_sha256"]
        assert source.shape[:2] == (512, 512)
        geometry = read(source_file.with_suffix(".json"))
        case = meta["case"]
        qc_dir = ROOT / "runs" / alias / "reconstruction/founddiff"
        volume_file = qc_dir / "ct" / (case + ".nii")
        receipt_path = qc_dir / "qc.json"
        axes = [panel["z_index"] for panel in meta["panels"]]
        instances = [panel["dicom_instance"] for panel in meta["panels"]]
        assert len(set(axes)) == 4 and [geometry["instance"][z] for z in axes] == instances
        assert axes == sorted(axes, reverse=True) or axes == sorted(axes)
        if receipt_path.exists():
            qc = read(receipt_path)
            assert qc["checkpoint_sha256"] == weights["ema_state_sha256"]
            assert qc["source_sha256"] == source_hash and qc["volume_sha256"] == digest(volume_file)
            aliases[alias] = digest(receipt_path)
            continue

        volumes = np.asarray(source.dataobj, dtype=np.float32)
        changed, samples = {}, []
        for z, instance in zip(axes, instances, strict=True):
            ld = volumes[:, :, z]
            # The training loader uses DICOM row-column order and maps HU to [0, 1].
            normalized = np.ascontiguousarray(np.clip((ld.T - MIN_HU) / (MAX_HU - MIN_HU), 0, 1))
            tensor = torch.from_numpy(normalized[None, None]).to(device)
            seed = SEED + int(case[1:]) * 10000 + instance
            torch.cuda.manual_seed(seed)
            predicted = model.sample([tensor], batch_size=1, last=True)[-1]
            values = (predicted[0, 0].cpu().numpy().T * (MAX_HU - MIN_HU) + MIN_HU).copy()
            assert values.shape == ld.shape and np.isfinite(values).all()
            assert values.min() >= MIN_HU - 1e-3 and values.max() <= MAX_HU + 1e-3
            outside_model_range = (ld < MIN_HU) | (ld > MAX_HU)
            values[outside_model_range] = ld[outside_model_range]
            changed[z] = values
            samples.append(dict(z_index=z, dicom_instance=instance, seed=seed,
                                retained_out_of_range_pixels=int(outside_model_range.sum()),
                                delta_mae_hu=float(np.abs(values - ld).mean())))
            print(alias, instance, samples[-1], flush=True)
        volume_file.parent.mkdir(parents=True, exist_ok=True)
        save_nifti(source, volumes, changed, volume_file)
        qc = dict(case=case, arm_pass=True, volume=str(volume_file), volume_sha256=digest(volume_file),
                  source_sha256=source_hash, source_manifest_sha256=digest(manifest),
                  checkpoint_sha256=weights["ema_state_sha256"], checkpoint_step=weights["checkpoint_step"],
                  sampling_steps=SAMPLE_STEPS, native_input_slices=axes, native_output_slices=axes,
                  plane_count_changed=len(changed), dicom_instances=instances, planes=samples,
                  normalization_hu=[MIN_HU, MAX_HU], numeric_writeback="float32 HU on original NIfTI grid",
                  label_coordinates_used=False, standard_dose_used=False,
                  torch_version=str(torch.__version__), physical_gpu=torch.cuda.get_device_name())
        dump(receipt_path, qc)
        aliases[alias] = digest(receipt_path)
        print("Wrote checked native NIfTI", alias, flush=True)
    assert len(aliases) == 4
    dump(ROOT / "admin/volumes_frozen.json", {"aliases": aliases, "checkpoint": weights})


if __name__ == "__main__":
    main()

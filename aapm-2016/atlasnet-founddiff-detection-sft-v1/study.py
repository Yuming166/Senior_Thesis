"""Shared split, data roots and frozen evaluation constants."""
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import os
import sys

PROJECT = Path(__file__).resolve().parent
BASE = PROJECT.parent
CHALLENGE = os.environ.get("FOUNDDIFF_CHALLENGE") == "1"
ROOT = PROJECT/"challenge" if CHALLENGE else PROJECT
MECHANISM = BASE / "atlasnet-founddiff-mechanism-v1"
FOUNDDIFF = BASE / "atlasnet-founddiff-four-v1"
ORIGINAL = BASE / "atlasnet-ld-blind-v1"
MODEL = BASE / "models/AtlasNet-Tumors/nnUnet_resencM_trained_lesion_3_organs"
LD = ROOT/"ct" if CHALLENGE else BASE/"detectors-v1/ct"
RD = BASE / "detectors-full-v1/ct"
LIVER = ROOT/"liver" if CHALLENGE else BASE/"feedback-study-v2/whole/organ"
TRAIN_CASES = ("L067","L109","L143","L286","L310","L333")
CHALLENGE_CASES = ("L205","L554","L562")
EXTRA_CHALLENGE_CASES = (*CHALLENGE_CASES,"L581")
HELD_CASES = tuple(os.environ.get("FOUNDDIFF_CHALLENGE_CASES", ",".join(CHALLENGE_CASES)).split(",")) if CHALLENGE else ("L096","L192")
assert not CHALLENGE or set(HELD_CASES) <= set(EXTRA_CHALLENGE_CASES)
EXCLUDED = ("L291","L506")
ARMS = ("raw","founddiff","fidelity","detection_sft","domain_adapter","routine")
ALL_ARMS = ("raw","founddiff","legacy","fidelity","detection_sft","domain_adapter","routine")
CHECKPOINT = MODEL / "fold_all/checkpoint_final.pth"
SEED = 221106
sys.path.insert(0, str(BASE / "atlasnet-interface-recovery-v1"))
from common import digest, dump, read, save, table, THRESHOLD


def local_module(name, path):
    spec = spec_from_file_location(name, path)
    mod = module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def arm_volume(case, arm):
    return ROOT / "runs" / case / "ct" / arm / (case+".nii")


def lock_protocol():
    assert len(set(TRAIN_CASES + HELD_CASES + EXCLUDED)) == 10
    plan = dict(train=list(TRAIN_CASES), heldout_development=list(HELD_CASES), excluded_mechanism=list(EXCLUDED),
                external_confirmation=False, fixed_atlas_threshold=THRESHOLD, arms=list(ARMS),
                all_slices_founddiff=True, all_liver_sliding_window_for_correction=True,
                weights_sha256=digest(CHECKPOINT), seed=SEED)
    path = ROOT/"admin/protocol.json"
    if path.exists():
        assert read(path)==plan
    else:
        dump(path,plan)


if __name__ == "__main__":
    lock_protocol()

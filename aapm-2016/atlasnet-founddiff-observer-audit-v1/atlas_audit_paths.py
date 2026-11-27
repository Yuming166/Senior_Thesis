"""Paths used for locked whole-volume comparisons."""
from pathlib import Path
HERE=Path(__file__).resolve().parent
B=HERE.parent


def native_ct(case,arm):
    if arm=="raw":
        return B/"detectors-v1/ct"/(case+".nii")
    if arm=="routine":
        return B/"detectors-full-v1/ct"/(case+".nii")
    return HERE/"inputs"/arm/(case+".nii")


def native_map(case,arm):
    if arm in ("raw","routine"):
        root=B/("atlasnet-ld-blind-v1" if arm=="raw" else "atlasnet-full-dose-v1")/"inference"
    else:
        root=HERE/"runs"/arm
    return root/case/"liver_lesion_probability.nii.gz"

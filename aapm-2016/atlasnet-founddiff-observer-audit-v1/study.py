"""Inputs and scope for the training-patient observer audit."""
from pathlib import Path
from importlib.util import spec_from_file_location,module_from_spec
import sys

ROOT=Path(__file__).resolve().parent
BASE=ROOT.parent
SFT=BASE/"atlasnet-founddiff-detection-sft-v1"
ATLAS=BASE/"atlasnet-ld-blind-v1"
ND=BASE/"atlasnet-full-dose-v1"
CT=BASE/"detectors-v1/ct"
REF=BASE/"detectors-full-v1/ct"
LIVER=BASE/"feedback-study-v2/whole/organ"
VESSEL=BASE/"detectors-v1/runs/liver_vessels"
TRAIN=("L067","L109","L143","L286","L310","L333")
sys.path.insert(0,str(BASE/"atlasnet-interface-recovery-v1"))
from common import digest,dump,save,read,table,THRESHOLD


def module(name,path):
    spec=spec_from_file_location(name,path)
    obj=module_from_spec(spec)
    spec.loader.exec_module(obj)
    return obj


def input_path(case,arm):
    if arm=="raw":
        return CT/(case+".nii")
    if arm=="routine":
        return REF/(case+".nii")
    return ROOT/"inputs"/arm/(case+".nii")


def output_path(case,arm):
    if arm=="raw":
        return ATLAS/"inference"/case
    if arm=="routine":
        return ND/"inference"/case
    return ROOT/"runs"/arm/case

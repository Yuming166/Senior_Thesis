"""Run the immutable whole-volume AtlasNet inference/export against isolated CT paths."""
from pathlib import Path
import sys
from study import ROOT as HERE, ORIGINAL, CHALLENGE, LD, HELD_CASES, arm_volume, digest, read

arm,case = sys.argv.pop(1),sys.argv.pop(1)
assert arm in ("raw","founddiff","legacy","fidelity","detection_sft","domain_adapter") and case in HELD_CASES
assert arm!="raw" or CHALLENGE
assert not (arm=="domain_adapter" and sys.argv[1]!="export")
ct = LD/(case+".nii") if arm=="raw" else arm_volume(case,"founddiff" if arm=="domain_adapter" else arm)
qc=read(ct.with_suffix(".json"))
assert digest(ct)==qc["sha256"]
CT_INPUT=ct.parent
OUTPUT_ROOT=HERE/"runs"/case/"atlas"/arm
source=ORIGINAL/"inference/run.py"
assert digest(source)==read(ORIGINAL/"inference/settings.lock.json")["runner_sha256"]
text=source.read_text()
for start,end in (
    ("ROOT = Path(__file__).resolve().parent","ROOT = OUTPUT_ROOT"),
    ("CT = Path('/mnt/data/ymgao/aapm-2016/detectors-v1/ct')","CT = CT_INPUT"),
    ("complete native low-dose volume;","complete native volume on the original CT grid;"),
):
    assert text.count(start)==1
    text=text.replace(start,end)
exec(compile(text,str(source),"exec"))

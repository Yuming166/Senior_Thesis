"""Run the frozen inference code with per-target input and output paths."""
from pathlib import Path
import sys

from common import RUNS, RAW_ATLAS, digest, load_json, TARGETS

target = sys.argv.pop(1)
assert target in TARGETS
pid = target.split("_")[0]
trial = RUNS / target
CT_INPUT = trial / "reconstruction/routine_four/ct"
OUTPUT_ROOT = trial / "detection/routine_four/native"
base = RAW_ATLAS / "inference"
upstream = base / "run.py"
lock = load_json(base / "settings.lock.json")
assert digest(upstream) == lock["runner_sha256"]
qc = load_json(CT_INPUT.parent / "qc.json")
assert qc["arm_pass"] and qc["case"] == pid and qc["target"] == target
assert digest(CT_INPUT / f"{pid}.nii") == qc["output_sha256"]
source = upstream.read_text()
for old,new in (
    ("ROOT = Path(__file__).resolve().parent", "ROOT = OUTPUT_ROOT"),
    ("CT = Path('/mnt/data/ymgao/aapm-2016/detectors-v1/ct')", "CT = CT_INPUT"),
    ("complete native low-dose volume;", "native low-dose grid with four aligned routine-dose planes;"),
):
    assert source.count(old) == 1
    source = source.replace(old,new)
exec(compile(source,str(upstream),"exec"))

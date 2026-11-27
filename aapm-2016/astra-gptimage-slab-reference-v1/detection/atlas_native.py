"""Use the unchanged frozen inference implementation with this experiment's input/output roots."""
from pathlib import Path
import hashlib
import json

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
CT_INPUT = ROOT / "reconstruction/routine_four/ct"
OUTPUT_ROOT = HERE / "routine_four/native"

base = ROOT.parent / "atlasnet-ld-blind-v1/inference"
upstream = base / "run.py"
lock = json.loads((base / "settings.lock.json").read_text())
assert hashlib.sha256(upstream.read_bytes()).hexdigest() == lock["runner_sha256"]
qc = json.loads((CT_INPUT.parent / "qc.json").read_text())
assert qc["arm_pass"] is True
with (CT_INPUT/"L143.nii").open("rb") as f:
    assert hashlib.file_digest(f,"sha256").hexdigest() == qc["output_sha256"]
text = upstream.read_text()
for previous, current in (
    ("ROOT = Path(__file__).resolve().parent", "ROOT = OUTPUT_ROOT"),
    ("CT = Path('/mnt/data/ymgao/aapm-2016/detectors-v1/ct')", "CT = CT_INPUT"),
):
    assert text.count(previous)==1
    text=text.replace(previous,current)
exec(compile(text,str(upstream),"exec"))

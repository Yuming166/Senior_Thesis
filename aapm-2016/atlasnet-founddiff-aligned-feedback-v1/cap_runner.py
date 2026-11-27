"""Use the locked native AtlasNet pipeline for the bounded-gradient arms."""
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parent
BASE=ROOT.parent
assert sys.argv[1] in ("reference","fidelity","aligned","limited")
arm=sys.argv.pop(1)
CT_INPUT=ROOT/"cap"/"inputs"/arm
OUTPUT_ROOT=ROOT/"cap"/"runs"/arm
assert len(sys.argv)>=3
case=sys.argv[2]
assert case in ("L067","L143")
path=CT_INPUT/(case+".nii")
qc=json.loads(path.with_suffix(".json").read_text())
with path.open("rb") as f:
    assert hashlib.file_digest(f,"sha256").hexdigest()==qc["sha256"]
source=BASE/"atlasnet-ld-blind-v1/inference/run.py"
with source.open("rb") as f:
    assert hashlib.file_digest(f,"sha256").hexdigest()==json.loads(source.with_name("settings.lock.json").read_text())["runner_sha256"]
code=source.read_text()
for prev,new in (
    ("ROOT = Path(__file__).resolve().parent","ROOT = OUTPUT_ROOT"),
    ("CT = Path('/mnt/data/ymgao/aapm-2016/detectors-v1/ct')","CT = CT_INPUT"),
):
    assert code.count(prev)==1
    code=code.replace(prev,new)
exec(compile(code,str(source),"exec"))

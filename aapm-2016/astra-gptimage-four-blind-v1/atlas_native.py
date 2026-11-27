"""Reuse the original frozen AtlasNet runner with isolated paths for each image."""
from pathlib import Path
import hashlib
import json
import sys

ROOT=Path(__file__).resolve().parent
BASE=ROOT.parent
alias=sys.argv.pop(1)
version=sys.argv.pop(1)
trial=ROOT/"runs"/alias
CT_INPUT=trial/"reconstruction"/version/"ct"
OUTPUT_ROOT=trial/"detection"/version/"native"
prior=BASE/"atlasnet-ld-blind-v1/inference"
lock=json.loads((prior/"settings.lock.json").read_text())
upstream=prior/"run.py"
assert hashlib.sha256(upstream.read_bytes()).hexdigest()==lock["runner_sha256"]
qc=json.loads((CT_INPUT.parent/"qc.json").read_text())
assert qc["arm_pass"] is True
with (CT_INPUT/(qc["case"]+".nii")).open("rb") as f:
    assert hashlib.file_digest(f,"sha256").hexdigest()==qc["volume_sha256"]
text=upstream.read_text()
for prev,sub in (
    ("ROOT = Path(__file__).resolve().parent","ROOT = OUTPUT_ROOT"),
    ("CT = Path('/mnt/data/ymgao/aapm-2016/detectors-v1/ct')","CT = CT_INPUT"),
    ("complete native low-dose volume;","native low-dose grid with four generated planes;"),
):
    assert text.count(prev)==1
    text=text.replace(prev,sub)
exec(compile(text,str(upstream),"exec"))

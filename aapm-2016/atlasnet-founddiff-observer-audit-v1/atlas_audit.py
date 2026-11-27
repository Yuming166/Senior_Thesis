"""Run the fully locked AtlasNet detector with an isolated native input."""
from pathlib import Path
import sys
from study import ROOT as AUDIT, ATLAS, TRAIN, digest, read, input_path,output_path

arm,case=sys.argv.pop(1),sys.argv.pop(1)
assert case in TRAIN and arm in ("founddiff","fit_fidelity","fit_task","routine_core")
ct=input_path(case,arm)
qc=read(ct.with_suffix(".json"))
assert digest(ct)==qc["sha256"]
CT_INPUT=ct.parent
OUTPUT_ROOT=output_path(case,arm).parent
source=ATLAS/"inference/run.py"
assert digest(source)==read(ATLAS/"inference/settings.lock.json")["runner_sha256"]
code=source.read_text()
for prev,new in (
    ("ROOT = Path(__file__).resolve().parent","ROOT = OUTPUT_ROOT"),
    ("CT = Path('/mnt/data/ymgao/aapm-2016/detectors-v1/ct')","CT = CT_INPUT"),
):
    assert code.count(prev)==1
    code=code.replace(prev,new)
exec(compile(code,str(source),"exec"))

"""Use identical frozen display-to-HU gates and registration for every attempt."""
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parent
BASE=ROOT.parent
OLD=BASE/"astra-gptimage-paired-pilot-v1/reconstruction"
alias, arm = sys.argv[1:]
trial = ROOT/"runs"/alias
path = OLD/"reconstruct.py"
spec=spec_from_file_location("frozen_geometry",path)
ref=module_from_spec(spec)
spec.loader.exec_module(ref)
# Use the legacy correction and identical quality thresholds for both arms.
expected=json.loads((BASE/"astra-gptimage-contrast-v2/reconstruction/contrast_protocol.json").read_text())
assert ref.sha(path)==expected["old_reconstruction_code_sha256"]
ref.STUDY=trial
ref.HERE=trial/"reconstruction"
ref.HERE.mkdir(exist_ok=True)
ref.ARMS=("direct1","direct2","guided1","guided2")
if arm=="self-test":
    stats=ref.process(arm,True)
    ref.save_json(ref.HERE/"identity.json",dict(arm_pass=stats["arm_pass"],pixel_identity=True,panels=len(stats["panels"])))
else:
    result=ref.process(arm)
    print(alias,arm,"passes QC",result["arm_pass"],flush=True)

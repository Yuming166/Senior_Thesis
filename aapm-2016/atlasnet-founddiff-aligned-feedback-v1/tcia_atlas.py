"""Run the same frozen, whole-volume AtlasNet pipeline on locked TCIA training scans."""
import json
from pathlib import Path
import re
import sys

from tcia_index import STUDY
from cap_prepare import sha
from official_roi import BASE

assert sys.argv[1] in ("routine","founddiff","scope") or re.fullmatch(r"scope-L\d{3}_\d+",sys.argv[1])
arm=sys.argv.pop(1)
case=sys.argv[2]
allowed=json.loads((STUDY/"admin/首批转移灶训练病例冻结.json").read_text())["cases"]
assert case in allowed
location=STUDY/"data"/"pilot"/case
source_image=location/(arm+".nii")
proof=json.loads((location/"pair_verified.json").read_text())
if arm!="routine":
    assert sha(source_image)==json.loads(source_image.with_suffix(".json").read_text())["sha256"]
else:
    assert sha(source_image)==proof["archive_sha256"]["routine"]
CT_INPUT=STUDY/"inputs"/arm
CT_INPUT.mkdir(parents=True,exist_ok=True)
link=CT_INPUT/(case+".nii")
if not link.exists():
    try:
        link.symlink_to(source_image)
    except FileExistsError:
        pass
assert link.resolve()==source_image
OUTPUT_ROOT=STUDY/"runs"/arm
source=BASE/"atlasnet-ld-blind-v1/inference/run.py"
assert sha(source)==json.loads(source.with_name("settings.lock.json").read_text())["runner_sha256"]
code=source.read_text()
for prev,new in (
    ("ROOT = Path(__file__).resolve().parent","ROOT = OUTPUT_ROOT"),
    ("CT = Path('/mnt/data/ymgao/aapm-2016/detectors-v1/ct')","CT = CT_INPUT"),
):
    assert code.count(prev)==1
    code=code.replace(prev,new)
exec(compile(code,str(source),"exec"))

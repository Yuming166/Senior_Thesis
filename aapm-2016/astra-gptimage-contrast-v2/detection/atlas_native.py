"""Apply the previously locked AtlasNet inference code to an admitted four-slice hybrid volume."""
import hashlib
import json
import os
from pathlib import Path

DETECT = Path(__file__).resolve().parent
STUDY = DETECT.parent
DATA = STUDY.parent
arm = os.environ['PILOT_IMAGE_ARM']
if arm not in ('ref1','ref2','quant1','quant2'):
    raise ValueError(arm)
arm_root = STUDY / 'reconstruction' / arm
if json.loads((arm_root/'qc.json').read_text())['arm_pass'] is not True:
    raise ValueError(f'{arm}: raster QC did not pass')
base = DATA/'atlasnet-ld-blind-v1/inference'
upstream = base/'run.py'
rules = json.loads((base/'settings.lock.json').read_bytes())
assert hashlib.sha256(upstream.read_bytes()).hexdigest()==rules['runner_sha256']
source = upstream.read_text()
for a,b in [
    ('ROOT = Path(__file__).resolve().parent', 'ROOT = Path(__file__).resolve().parent / arm / "native"'),
    ("CT = Path('/mnt/data/ymgao/aapm-2016/detectors-v1/ct')", "CT = arm_root / 'ct'"),
    ('complete native low-dose volume;', 'low-dose native grid with four admitted raster-derived slices;'),
]:
    assert source.count(a)==1
    source = source.replace(a,b)
exec(compile(source,str(upstream),'exec'))

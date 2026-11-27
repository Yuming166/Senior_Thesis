"""Run the signed AtlasNet over an immutable experiment input."""
import sys
from pathlib import Path
from shared_common import LOCK, OUT, locate, protocol, read, sha

plan=protocol()
arm=sys.argv.pop(1)
case=sys.argv[2]
from shared_common import cohorts
g=cohorts()
train_scope = arm.startswith(f"screen-scope-{case}_")
assert case=="L229" or case in g["validation"] or (case in g["train"] and
    (arm in ("founddiff", "routine") or train_scope))
if arm in ("founddiff","routine","low"):
    d=locate(case)
    f=d/(arm+".nii")
    q=read(d/"pair_verified.json")
    expected=read(f.with_suffix(".json"))["sha256"] if arm=="founddiff" else q["archive_sha256"][arm]
    CT_INPUT=OUT/"inputs"/arm
    CT_INPUT.mkdir(parents=True,exist_ok=True)
    link=CT_INPUT/(case+".nii")
    if not link.exists():
        try:
            link.symlink_to(f)
        except FileExistsError:
            pass
    assert link.resolve()==f
else:
    CT_INPUT=OUT/"inputs"/arm
    f=CT_INPUT/(case+".nii")
    stamp=read(f.with_suffix(".json"))
    if train_scope:
        assert stamp["training_only"] and stamp["target"] == arm.removeprefix("screen-scope-")
    expected=stamp["sha256"]
assert sha(f)==expected
OUTPUT_ROOT=OUT/"runs"/arm
source=LOCK/"inference/run.py"
assert sha(source)==read(source.with_name("settings.lock.json"))["runner_sha256"]
code=source.read_text()
for prev,new in (("ROOT = Path(__file__).resolve().parent","ROOT = OUTPUT_ROOT"),
    ("CT = Path('/mnt/data/ymgao/aapm-2016/detectors-v1/ct')","CT = CT_INPUT")):
    assert code.count(prev)==1
    code=code.replace(prev,new)
if sys.argv[1]=="export" and (OUT/"admin/channel_resampling_verified.json").is_file():
    needle="from nnunetv2.inference.export_prediction import convert_predicted_logits_to_segmentation_with_correct_shape"
    assert code.count(needle)==1
    code=code.replace(needle,"from shared_export import convert as convert_predicted_logits_to_segmentation_with_correct_shape")
    token="meta.update({'native_shape_xyz'"
    assert code.count(token)==1
    code=code.replace(token,"meta.update({'original_resampler_parallel_channels':4,'native_shape_xyz'")
exec(compile(code,str(source),"exec"))

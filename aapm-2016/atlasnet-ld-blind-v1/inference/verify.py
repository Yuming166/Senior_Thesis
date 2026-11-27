"""Recheck the frozen inference recipe and stage hashes before publishing the batch index."""
import datetime as dt
import hashlib
import json
from pathlib import Path

base = Path(__file__).resolve().parent
source_root = Path('/mnt/data/ymgao/aapm-2016/detectors-v1/ct')
def sha(file):
    with file.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

recipe_file = base / 'settings.lock.json'
recipe = json.loads(recipe_file.read_text())
runner = sha(base / 'run.py')
assert runner == recipe['runner_sha256']
ids = sorted(p.stem for p in source_root.glob('*.nii'))
assert len(ids)==10
rows = []
models_checked = set()
for name in ids:
    case = base / name
    stamp = case / 'complete.json'
    m = json.loads(stamp.read_text())
    assert m['case']==name
    assert m['native_affine_validated'] and m['hard_equals_probability_gt_0.5']
    assert m['probability_dtype']=='float32'
    assert m['source_sha256']==sha(source_root / (name+'.nii'))
    assert m['infer_runner_sha256']==runner==m['export_runner_sha256']
    assert m['checkpoint']=='fold_all/'+recipe['checkpoint'] and m['configuration']==recipe['checkpoint_inspected']['configuration']
    assert m['mirror_axes']==recipe['checkpoint_inspected']['inference_allowed_mirroring_axes']
    assert m['mirror_ensemble_size']==recipe['inference_views'] and m['tile_step_size']==recipe['tile_step_size']
    assert m['gaussian']==recipe['gaussian'] and m['lesion_channel_zero_based']==recipe['probability_output_channel']
    assert m['lesion_native_hard_label']==recipe['hard_class']
    assert m['model_sha256']['fold_all/checkpoint_final.pth']==recipe['checkpoint_sha256']
    for file,h in m['model_sha256'].items():
        path = Path(m['model_dir'])/file
        if (path,h) not in models_checked:
            assert sha(path)==h
            models_checked.add((path,h))
    assert set(m['outputs_sha256'])=={'segmentation.nii.gz','liver_lesion_probability.nii.gz'}
    for path,h in m['outputs_sha256'].items():
        assert sha(case/path)==h
    rows.append({'case':name,'manifest':f'{name}/complete.json','manifest_sha256':sha(stamp),'source_sha256':m['source_sha256'],
                 'outputs_sha256':m['outputs_sha256'],'native_shape_xyz':m['native_shape_xyz']})
audit = {'created_utc':dt.datetime.now(dt.timezone.utc).isoformat(),'count':len(rows),'settings_sha256':sha(recipe_file),
         'runner_sha256':runner,'verify_script_sha256':sha(Path(__file__)),'cases':rows}
tmp = base / '.verified_batch.json.tmp'
tmp.write_text(json.dumps(audit,indent=2,sort_keys=True)+'\n')
tmp.replace(base / 'verified_batch.json')
print(f'Verified {len(rows)} cases, 20 volumes and all input/model hashes.')

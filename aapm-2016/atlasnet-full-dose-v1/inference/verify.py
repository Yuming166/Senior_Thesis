"""Recheck the frozen inference recipe and stage hashes before publishing the batch index."""
import datetime as dt
import hashlib
import json
from pathlib import Path

base = Path(__file__).resolve().parent
source_root = Path('/mnt/data/ymgao/aapm-2016/detectors-full-v1/ct')
raw = base.parent.parent / 'atlasnet-ld-blind-v1/inference'
def sha(file):
    with file.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

recipe_file = base / 'settings.lock.json'
recipe = json.loads(recipe_file.read_text())
runner = sha(base / 'run.py')
assert runner == recipe['runner_sha256']
assert sha(raw/'settings.lock.json')==recipe['source_ld_lock_sha256']
assert sha(raw/'run.py')==recipe['source_ld_runner_sha256']
allowed = (raw/'run.py').read_text().replace('whole low-dose NIfTIs','whole regular-dose NIfTIs').replace('/detectors-v1/ct','/detectors-full-v1/ct').replace('complete native low-dose volume','complete native regular-dose volume')
assert allowed == (base/'run.py').read_text()

ids = sorted(p.stem for p in source_root.glob('*.nii'))
assert len(ids)==10
rows = []
models_checked = set()
for name in ids:
    case = base / name
    stamp = case / 'complete.json'
    m = json.loads(stamp.read_text())
    assert m['case']==name
    ld = json.loads((raw/name/'complete.json').read_bytes())
    same_fields = ('checkpoint','model_sha256','trainer','configuration','tile_step_size','gaussian','mirror_axes',
                   'mirror_ensemble_size','patch_size','model_spacing_zyx_mm','device','device_name','cuda_autocast',
                   'cudnn_benchmark','cpu_threads_inference','accumulation_device','logit_dtype','versions','pytorch_cuda','cudnn',
                   'lesion_channel_zero_based','lesion_native_hard_label','native_shape_xyz','native_affine','native_spacing_xyz_mm')
    assert all(m[k]==ld[k] for k in same_fields), (name, [k for k in same_fields if m[k]!=ld[k]])
    # The allocator cap is a worker resource limit. The historical workers
    # reserved either 4.5 or 5.5 GiB, and both computations used CPU accumulation.
    assert ld['vram_cap_gib'] in (4.5,5.5) and m['vram_cap_gib']==5.5
    assert m['source_file']==str(source_root / (name + '.nii')) and m['source_sha256']!=ld['source_sha256']
    assert m['source_file'] != ld['source_file']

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
                 'outputs_sha256':m['outputs_sha256'],'native_shape_xyz':m['native_shape_xyz'], 'low_and_full_reservation_caps_gib':[ld['vram_cap_gib'],m['vram_cap_gib']]})
audit = {'created_utc':dt.datetime.now(dt.timezone.utc).isoformat(),'count':len(rows),'settings_sha256':sha(recipe_file),
         'runner_sha256':runner,'verify_script_sha256':sha(Path(__file__)),'cases':rows}
tmp = base / '.verified_batch.json.tmp'
tmp.write_text(json.dumps(audit,indent=2,sort_keys=True)+'\n')
tmp.replace(base / 'verified_batch.json')
print(f'Verified {len(rows)} cases, 20 volumes and all input/model hashes.')

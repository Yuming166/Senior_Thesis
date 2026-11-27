"""Run each locked volume/model once. Old model code consumes identical float32 HU representation for both arms."""
import argparse
import fcntl
import hashlib
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
DATA = STUDY.parent
PREVIOUS = DATA / 'detectors-v1'
FIRST = DATA / 'feedback-study-v2/whole/first/ct'
RUNS = HERE / 'runs'
CASES = sorted(p.stem for p in FIRST.glob('*.nii'))
ARMS = ('baseline', 'guided')
TASKS = ('liver_lesions', 'liver_vessels', 'clip_universal')
assert len(CASES) == 10
for var in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[var] = '4'
os.environ['nnUNet_compile'] = 'False'

def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

def atomic_json(path, obj):
    tmp = path.with_suffix('.partial.json')
    tmp.write_text(json.dumps(obj, indent=2))
    tmp.replace(path)

def official_ct(case, arm):
    return STUDY / 'generator' / f'{case}-{arm}.nii.gz'

def source_file(case, arm):
    return FIRST / f'{case}.nii' if arm == 'baseline' else official_ct(case, arm)

def input_ct(case, arm):
    import nibabel as nib
    import numpy as np
    dst_dir = HERE / 'input' / arm
    dst_dir.mkdir(parents=True, exist_ok=True)
    dst = dst_dir / f'{case}.nii'
    with (dst_dir / f'{case}.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not dst.exists():
            src = source_file(case, arm)
            image = nib.load(src)
            original = nib.load(PREVIOUS / 'ct' / f'{case}.nii')
            assert image.shape == original.shape and np.allclose(image.affine, original.affine, rtol=0, atol=1e-4)
            hu = image.get_fdata(dtype=np.float32)
            assert np.isfinite(hu).all()
            header = image.header.copy()
            header.set_data_dtype(np.float32)
            target = nib.Nifti1Image(hu, image.affine, header)
            tmp = dst_dir / f'{case}.partial.nii'
            nib.save(target, tmp)
            check = nib.load(tmp)
            assert check.dataobj.slope == 1 and check.dataobj.inter == 0
            assert np.array_equal(np.asarray(check.dataobj), hu) and np.array_equal(check.affine, image.affine)
            atomic_json(dst.with_suffix('.json'), dict(source=str(src),source_sha256=digest(src),
                        hu_float32_nifti_sha256=digest(tmp),shape=list(hu.shape),range_hu=[float(hu.min()),float(hu.max())],
                        original_dtype=str(image.get_data_dtype()),unit_slope=True))
            tmp.replace(dst)
    return dst

def next_jobs(tasks):
    for task in tasks:
        for case in CASES:
            for arm in ARMS:
                if source_file(case, arm).is_file():
                    yield task, case, arm

def run(gpu, tasks, stop_when=None):
    os.environ['CUDA_VISIBLE_DEVICES'] = gpu
    os.environ['TOTALSEG_HOME_DIR'] = str(HERE / ('runtime-gpu-' + gpu))
    os.environ['TOTALSEG_WEIGHTS_PATH'] = str(PREVIOUS / 'weights/models')
    import torch
    torch.set_num_threads(4)
    # Both types of readers use independent Python processes to isolate the historical MONAI dependency.
    clip = None
    if 'clip_universal' in tasks:
        assert len(tasks) == 1
        sys.path.insert(0, str(PREVIOUS / 'code'))
        import infer_universal as clip
        net = clip.load_model()
    else:
        from totalsegmentator.config import setup_totalseg, set_config_key
        from totalsegmentator.python_api import totalsegmentator
        setup_totalseg()
        set_config_key('send_usage_stats', False)
        set_config_key('statistics_disclaimer_shown', True)
    while True:
        if stop_when and Path(stop_when).exists():
            return
        done = sum((RUNS / arm / task / f'{case}.json').is_file()
                   for task in tasks for case in CASES for arm in ARMS)
        if done == len(tasks)*len(CASES)*len(ARMS):
            return
        advanced = False
        for task, case, arm in next_jobs(tasks):
            out = RUNS / arm / task
            out.mkdir(parents=True, exist_ok=True)
            dst = out / f'{case}.nii.gz'
            audit = out / f'{case}.json'
            if audit.exists():
                continue
            with (out / f'{case}.lock').open('w') as lock:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    continue
                if audit.exists():
                    continue
                src = input_ct(case, arm)
                start = time.monotonic()
                free = torch.cuda.mem_get_info()[0]/1024**2
                if free < 2600:
                    print('waiting for memory', gpu, round(free), flush=True)
                    time.sleep(4)
                    break
                print('start',gpu,task,case,arm,round(free),time.strftime('%H:%M:%S'),flush=True)
                if clip:
                    # Original function reads its output destination from root/'runs/clip_universal'.
                    clip.root = HERE / 'clip-work' / arm
                    alias = clip.root / 'runs' / task
                    alias.parent.mkdir(exist_ok=True, parents=True)
                    if not alias.exists():
                        alias.symlink_to(out, target_is_directory=True)
                    clip.run(net, src)
                else:
                    temp = dst.with_name(f'{case}.partial.nii.gz')
                    totalsegmentator(src,temp,task=task,ml=True,device='gpu',nr_thr_resamp=2,nr_thr_saving=1,quiet=True)
                    temp.replace(dst)
                elapsed = round(time.monotonic() - start, 2)
                import nibabel as nib
                import numpy as np
                src_im, pred = nib.load(src), nib.load(dst)
                assert pred.shape == src_im.shape and np.allclose(src_im.affine,pred.affine,rtol=0,atol=.001)
                meta = json.loads(src.with_suffix('.json').read_text())
                atomic_json(audit, dict(arm=arm, model=task, case=case, seconds=elapsed, gpu=gpu,
                            free_mib_at_start=round(free),input_nifti_sha256=meta['hu_float32_nifti_sha256'],
                            mask_sha256=digest(dst), torch_version=torch.__version__,
                            device=torch.cuda.get_device_name(), completed_local=time.strftime('%Y-%m-%dT%H:%M:%S%z')))
                print('finished',gpu,task,case,arm,elapsed,flush=True)
                advanced = True
                torch.cuda.empty_cache()
            if stop_when and Path(stop_when).exists():return
        if not advanced:time.sleep(3)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('gpu')
    parser.add_argument('tasks',nargs='+',choices=TASKS)
    parser.add_argument('--stop-when')
    a = parser.parse_args()
    run(a.gpu, a.tasks,a.stop_when)

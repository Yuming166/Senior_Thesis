"""Run the locked AtlasNet inference protocol on complete held-out G²CR-FPN volumes."""
import argparse
import datetime as dt
import fcntl
import hashlib
import json
import os
from pathlib import Path
import pickle
import tempfile
import time

STUDY = Path(__file__).resolve().parent
ROOT = STUDY / 'g2cr' / 'atlasnet'
CT = STUDY / 'g2cr' / 'ct'
MODEL = Path('/mnt/data/ymgao/aapm-2016/models/AtlasNet-Tumors/nnUnet_resencM_trained_lesion_3_organs')
WEIGHTS = MODEL / 'fold_all' / 'checkpoint_final.pth'
parser = argparse.ArgumentParser()
parser.add_argument('mode', choices=['infer','export'])
parser.add_argument('cases', nargs='+')
parser.add_argument('--device', default='cpu', choices=['cuda','cpu'])
parser.add_argument('--threads', type=int, default=3)
parser.add_argument('--vram-gib', type=float, default=5.5)
parser.add_argument('--watch', action='store_true')
args = parser.parse_args()

for key in ['MPLCONFIGDIR', 'TORCH_HOME', 'CUDA_CACHE_PATH', 'XDG_CACHE_HOME', 'TMPDIR']:
    path = ROOT / '.runtime' / key
    path.mkdir(parents=True, exist_ok=True)
    os.environ[key] = str(path)
tempfile.tempdir = os.environ['TMPDIR']
os.environ['nnUNet_def_n_proc'] = str(args.threads)
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = str(args.threads)
os.environ['OMP_NUM_THREADS'] = str(args.threads)
os.environ['nnUNet_compile'] = 'false'
os.environ['CUDNN_CONV_WSCAP_DBG'] = '512'

import importlib.metadata as im
import nibabel as nib
import numpy as np
import torch
from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
from nnunetv2.inference.export_prediction import convert_predicted_logits_to_segmentation_with_correct_shape
from nnunetv2.utilities.plans_handling.plans_handler import PlansManager

torch.set_num_threads(args.threads)
torch.set_num_interop_threads(1)
def sha(path):
    return hashlib.file_digest(open(path, 'rb'), 'sha256').hexdigest()
def now():
    return dt.datetime.now(dt.timezone.utc).isoformat()
def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + '\n')
def read_json(path):
    return json.loads(path.read_text())
ids = args.cases or sorted(f.stem for f in CT.glob('*.nii'))
assert len(ids) > 0 and all(name.startswith('L') and name[1:].isdigit() and len(name) == 4 for name in ids)
stages = ROOT / '.stages'
stages.mkdir(exist_ok=True)
pred = None
model_hashes = {str(f.relative_to(MODEL)): sha(f) for f in [WEIGHTS, MODEL / 'dataset.json', MODEL / 'plans.json']}
lockdata = read_json(STUDY.parent / 'atlasnet-ld-blind-v1/inference/settings.lock.json')
assert model_hashes['fold_all/checkpoint_final.pth'] == lockdata['checkpoint_sha256']
dataset = read_json(MODEL/'dataset.json')
pm = PlansManager(read_json(MODEL/'plans.json'))
lm = pm.get_label_manager(dataset)
region = lm.foreground_regions.index(tuple(dataset['labels']['liver_lesion']))
assert region == 17 and lm.regions_class_order[region] == 23

def lock(name, mode):
    fd = open(stages / (name+'.'+mode+'.lock'),'a')
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        fd.close()
        return None
    return fd

def infer(name):
    global pred
    staged = stages / (name + '.logits')
    if staged.exists() or (ROOT/name/'complete.json').is_file():
        return
    if pred is None:
        if args.device == 'cuda':
            total = torch.cuda.get_device_properties(0).total_memory
            torch.cuda.set_per_process_memory_fraction(args.vram_gib*2**30/total)
        pred = nnUNetPredictor(tile_step_size=0.5, use_gaussian=True, use_mirroring=True,
                               perform_everything_on_device=False, device=torch.device(args.device),
                               verbose=True, allow_tqdm=True)
        pred.initialize_from_trained_model_folder(str(MODEL), ['all'], 'checkpoint_final.pth')
        torch.backends.cudnn.benchmark = False
        assert tuple(pred.allowed_mirroring_axes)==(0,1,2) and pred.configuration_manager.configuration == pm.get_configuration('3d_fullres').configuration
    start = now()
    file = CT / (name+'.nii')
    print(now(), 'preprocess', name, flush=True)
    raw = nib.load(STUDY.parent / 'detectors-v1' / 'ct' / (name+'.nii'))
    enhanced = nib.load(file)
    if raw.shape != enhanced.shape or not np.allclose(raw.affine, enhanced.affine, atol=1e-5, rtol=0):
        raise ValueError(f'Enhanced volume geometry differs for {name}')
    native = np.asanyarray(enhanced.dataobj)
    if not np.isfinite(native).all():
        raise ValueError(f'Invalid native HU volume for {name}')
    del native
    pp = pred.configuration_manager.preprocessor_class(verbose=True)
    data, _, props = pp.run_case([str(file)],None,pred.plans_manager,pred.configuration_manager,pred.dataset_json)
    print(now(), 'predict', name, flush=True)
    with torch.inference_mode():
        logits = pred.predict_logits_from_preprocessed_data(torch.from_numpy(data)).cpu()
    work = Path(tempfile.mkdtemp(prefix=name+'.',dir=stages))
    shape = list(logits.shape)
    np.save(work/'logits.npy',logits.numpy(),allow_pickle=False)
    with open(work/'props.pkl','wb') as f:
        pickle.dump(props,f)
    meta = {
        'case':name,'source_file':str(file),'source_sha256':sha(file),'model_dir':str(MODEL),'model_sha256':model_hashes,
        'checkpoint':'fold_all/checkpoint_final.pth','trainer':pred.trainer_name,'configuration':'3d_fullres',
        'input':'complete held-out G²CR-FPN output in HU on native low-dose grid; standard nnU-Net nonzero crop, normalization and planned resampling',
        'tile_step_size':0.5,'gaussian':True,'mirror_axes':list(pred.allowed_mirroring_axes),'mirror_ensemble_size':8,
        'patch_size':list(pred.configuration_manager.patch_size),'model_spacing_zyx_mm':list(pred.configuration_manager.spacing),
        'device':args.device,'physical_gpu':os.environ.get('CUDA_VISIBLE_DEVICES') if args.device=='cuda' else None,
        'device_name':torch.cuda.get_device_name(0) if args.device=='cuda' else 'CPU','cuda_autocast':args.device=='cuda',
        'cudnn_benchmark':False,'vram_cap_gib':args.vram_gib if args.device=='cuda' else None,'accumulation_device':'cpu',
        'logit_dtype':str(logits.dtype),'logit_shape':shape,'input_preprocessed_czyx':list(data.shape),
        'cpu_threads_inference':args.threads,'started_utc':start,'inference_finished_utc':now(),
        'versions':{pkg:im.version(pkg) for pkg in ('nnunetv2','torch','nibabel','numpy','dynamic-network-architectures')},
        'pytorch_cuda':torch.version.cuda,'cudnn':torch.backends.cudnn.version(),'lesion_channel_zero_based':region,
        'lesion_native_hard_label':int(lm.regions_class_order[region]),'infer_runner_sha256':sha(Path(__file__)),
    }
    write_json(work/'metadata.json',meta)
    work.rename(staged)
    print(now(), 'logits ready', name,flush=True)

def export(name):
    staged = stages / (name + '.logits')
    final = ROOT / name
    if not staged.is_dir() or (final/'complete.json').is_file():
        return
    meta = read_json(staged/'metadata.json')
    assert meta['model_sha256'] == model_hashes
    file = CT/(name+'.nii')
    assert meta['source_sha256'] == sha(file)
    with open(staged/'props.pkl','rb') as f:
        props = pickle.load(f)
    logits = np.load(staged/'logits.npy',mmap_mode='c',allow_pickle=False)
    work = Path(tempfile.mkdtemp(prefix=name+'.export.',dir=stages))
    print(now(), 'begin native export', name,flush=True)
    with torch.inference_mode():
        seg, probs = convert_predicted_logits_to_segmentation_with_correct_shape(
            torch.from_numpy(logits),pm,pm.get_configuration(meta['configuration']),lm,props,
            return_probabilities=True,num_threads_torch=args.threads)
    sp, pp = work/'segmentation.nii.gz', work/'liver_lesion_probability.nii.gz'
    pm.image_reader_writer_class().write_seg(seg,str(sp),props)
    target = nib.load(file)
    aff = props['nibabel_stuff']
    canon = nib.Nifti1Image(probs[region].transpose(2,1,0).astype(np.float32,copy=False),aff['reoriented_affine'])
    native = canon.as_reoriented(nib.orientations.ornt_transform(nib.orientations.axcodes2ornt('RAS'),nib.orientations.io_orientation(aff['original_affine'])))
    assert native.shape==target.shape and np.allclose(native.affine,target.affine,rtol=0,atol=1e-5)
    # Preserve input qform/sform codes and spatial units for the floating-point NIfTI.
    hdr = target.header.copy()
    hdr.set_data_dtype(np.float32)
    img = nib.Nifti1Image(np.asanyarray(native.dataobj),target.affine,hdr)
    nib.save(img,pp)
    del seg, probs, native, img, canon
    saved_seg,saved_prob = nib.load(sp),nib.load(pp)
    assert all(i.shape==target.shape and np.allclose(i.affine,target.affine,rtol=0,atol=1e-5) for i in [saved_seg,saved_prob])
    assert saved_prob.get_data_dtype() == np.float32
    s = np.asanyarray(saved_seg.dataobj)
    p = np.asanyarray(saved_prob.dataobj)
    assert np.isfinite(p).all() and p.min()>=0 and p.max()<=1 and np.array_equal(s==23,p>0.5)
    meta.update({'native_shape_xyz':list(target.shape),'native_affine':target.affine.tolist(),
        'native_spacing_xyz_mm':[float(v) for v in target.header.get_zooms()],'native_affine_validated':True,
        'hard_equals_probability_gt_0.5':True,'native_segmentation_export':'nnU-Net region conversion and model reader/writer',
        'probability_export':'nnU-Net native-grid sigmoid region channel; inverse NibabelIOWithReorient spatial orientation',
        'probability_dtype':'float32','probability_range':[float(p.min()),float(p.max())],
        'outputs_sha256':{sp.name:sha(sp),pp.name:sha(pp)},'completed_utc':now(),'export_runner_sha256':sha(Path(__file__))})
    write_json(work/'complete.json',meta)
    work.rename(final)
    # Native outputs are verified and committed before the large intermediate is released.
    (staged/'logits.npy').unlink()
    print(now(), 'published', name, flush=True)

while True:
    for name in ids:
        if (ROOT/name/'complete.json').exists():
            continue
        fd = lock(name,args.mode)
        if fd is None:
            continue
        try:
            (infer if args.mode=='infer' else export)(name)
        finally:
            fd.close()
    if not args.watch or all((ROOT/name/'complete.json').is_file() for name in ids):
        break
    time.sleep(4)

"""Independent Chainer CPU check of PyTorch per-layer activations and softmax."""
import argparse
import json
import sys
import types
from pathlib import Path

import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument('chainer_source', help='Unpacked, unchanged PyPI Chainer 7.8.1 source tree')
args = parser.parse_args()
sys.path.insert(0, args.chainer_source)
# NumPy 2 removed the old dtype registry; Chainer's as_strided imports its integer types.
np.sctypes = {'int': [np.int8, np.int16, np.int32, np.int64],
              'uint': [np.uint8, np.uint16, np.uint32, np.uint64],
              'float': [np.float16, np.float32, np.float64],
              'complex': [np.complex64, np.complex128]}
# This module only warns about Python 3.5.0, macOS BLAS, and duplicated optional
# backends. Avoid obsolete NumPy distutils and pkg_resources imports on Linux.
compat = types.ModuleType('chainer._environment_check')
compat.check = lambda: None
sys.modules[compat.__name__] = compat

import chainer
import chainer.functions as cf
import nibabel as nib
import torch
from infer import ROOT, AAPM, VesselUNet, WEIGHTS
from src.unet3d import UNet3D

torch.set_num_threads(1)
torch.backends.mkldnn.enabled = False
torch.backends.cudnn.allow_tf32 = False
ref = UNet3D(2)
chainer.serializers.load_npz(WEIGHTS, ref)
candidate = VesselUNet('cpu')
rng = np.random.default_rng(20261121)
synthetic = rng.uniform(80., 220., size=(16,16,16)).astype(np.float32)
ct = nib.load(AAPM/'detectors-v1/ct/L291.nii')
organ = nib.load(AAPM/'feedback-study-v2/whole/organ/L291.nii.gz')
from scipy import ndimage
center = np.rint(ndimage.center_of_mass(np.asanyarray(organ.dataobj))).astype(int)
bounds = tuple(slice(i-8,i+8) for i in center)
data = np.clip(np.asanyarray(ct.dataobj[bounds]).astype(np.float32), 80, 220)
details = {}
with chainer.using_config('train', False), chainer.no_backprop_mode(), torch.inference_mode():
    for label, data in [('synthetic',synthetic),('organ_centroid_patch_no_labels',data)]:
        a = data[None,None].copy()
        x = torch.from_numpy(a)
        v = chainer.Variable(a)
        first = ref.ce0(v)
        bn_relu = cf.relu(ref.bne0(first))
        # Isolate the transposed convolution separately in addition to full network.
        upinput = rng.uniform(0,3,size=(1,64,4,4,4)).astype('float32')
        pairs = {
            'first_conv':(first.array, candidate.conv('ce0',x).numpy()),
            'first_bn_relu':(bn_relu.array,candidate.block('ce0',x).numpy()),
            'deconv1':(ref.deconv1(chainer.Variable(upinput)).array,
                       candidate.up('deconv1',torch.from_numpy(upinput)).numpy()),
            'softmax':(ref(v).array,candidate(x).numpy())}
        info = {}
        for layer, (target, actual) in pairs.items():
            delta = np.abs(target-actual)
            info[layer] = {'max_abs':float(delta.max()),'mean_abs':float(delta.mean())}
        info['decision_mismatches'] = int((pairs['softmax'][0].argmax(1)!=pairs['softmax'][1].argmax(1)).sum())
        assert info['softmax']['max_abs'] < .0001 and info['decision_mismatches'] == 0, info
        details[label] = info
(ROOT/'backend-validation.json').write_text(json.dumps(dict(chainer=chainer.__version__,torch=torch.__version__,numpy=np.__version__,details=details),indent=2)+'\n')
print(json.dumps(details))

# Check one entire production-sized tile chosen by organ centroid, including final GPU precision.
from nibabel.processing import resample_to_output

if torch.cuda.is_available():
    volume = resample_to_output(ct,(1.,1.,1.),order=1)
    world = nib.affines.apply_affine(ct.affine, center)
    iso = nib.affines.apply_affine(np.linalg.inv(volume.affine), world)
    tile_start = np.floor(iso / 64).astype(int) * 64
    tile = tuple(slice(i,i+64) for i in tile_start)
    p = np.clip(np.asanyarray(volume.dataobj[tile]).astype('float32'),80,220)[None,None]
    assert p.shape == (1,1,64,64,64)
    with chainer.using_config('train',False), chainer.no_backprop_mode(), torch.inference_mode():
        official = ref(chainer.Variable(p)).array
        actual = VesselUNet('cuda')(torch.from_numpy(p).to('cuda')).cpu().numpy()
    delta = np.abs(official-actual)
    comparison = dict(case='L291', tile_start_isotropic_xyz=tile_start.tolist(),
                      canonical_patch_size=64, torch_device=torch.cuda.get_device_name(0),
                      chainer_device='CPU', gpu_tf32=False, max_abs_softmax=float(delta.max()),
                      mean_abs_softmax=float(delta.mean()), voxel_decision_mismatches=int((official.argmax(1)!=actual.argmax(1)).sum()),
                      total_voxels=64**3, positive_voxels=int(official.argmax(1).sum()))
    assert comparison['max_abs_softmax'] < .0001 and comparison['voxel_decision_mismatches'] <= 2, comparison
    (ROOT/'backend-full-tile-validation.json').write_text(json.dumps(comparison,indent=2)+'\n')
    print(comparison)

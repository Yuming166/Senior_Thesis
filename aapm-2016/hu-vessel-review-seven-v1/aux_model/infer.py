"""Run the Oslo-CoMet livermask vessel network on AAPM native low-dose CT."""
import hashlib
import itertools
import json
import os
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F
from nibabel.processing import resample_from_to, resample_to_output
from scipy import ndimage

ROOT = Path(__file__).resolve().parent
AAPM = ROOT.parents[1]
WEIGHTS = ROOT / 'weights/model-hepatic_vessel.npz'
PATCH = 64


def sha(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


class VesselUNet:
    def __init__(self, device):
        self.weights = {}
        with np.load(WEIGHTS) as archive:
            for name in archive.files:
                if not name.endswith('/N'):
                    self.weights[name] = torch.from_numpy(archive[name]).to(device)
        self.device = device

    def conv(self, name, x):
        w = self.weights
        return F.conv3d(x, w[name + '/W'], w[name + '/b'], padding=0 if name == 'lcl' else 1)

    def block(self, name, x):
        w = self.weights
        b = 'bn' + name[1:] + '/'
        y = self.conv(name, x)
        return F.relu(F.batch_norm(y, w[b + 'avg_mean'], w[b + 'avg_var'],
                                   w[b + 'gamma'], w[b + 'beta'], training=False, eps=2e-5))

    def up(self, name, x):
        return F.conv_transpose3d(x, self.weights[name + '/W'], stride=2)

    def __call__(self, x):
        e1 = self.block('ce1', self.block('ce0', x))
        e3 = self.block('ce3', self.block('ce2', F.max_pool3d(e1, 2)))
        e4 = self.block('ce4', F.max_pool3d(e3, 2))
        d4 = self.block('cd4', e4)
        d3 = self.block('cd3', torch.cat([self.up('deconv2', d4), e3], dim=1))
        d2 = self.block('cd2', d3)
        d1 = self.block('cd1', torch.cat([self.up('deconv1', d2), e1], dim=1))
        return F.softmax(self.conv('lcl', self.block('cd0', d1)), dim=1)


def write_image(array, source, dest):
    header = source.header.copy()
    header.set_data_dtype(array.dtype)
    header.set_slope_inter(1, 0)
    image = nib.Nifti1Image(array, source.affine, header)
    tmp = dest.with_name(dest.name[:-7] + '.partial.nii.gz')
    nib.save(image, tmp)
    tmp.replace(dest)


def run(case, model):
    ct_path = AAPM / 'detectors-v1' / 'ct' / (case + '.nii')
    mask_path = AAPM / 'feedback-study-v2' / 'whole' / 'organ' / (case + '.nii.gz')
    ct, organ = nib.load(ct_path), nib.load(mask_path)
    if ct.shape != organ.shape or not np.allclose(ct.affine, organ.affine, atol=1e-4, rtol=0):
        raise ValueError('Organ crop grid mismatch')
    ct_1mm = resample_to_output(ct, (1., 1., 1.), order=1)
    liver = np.asanyarray(resample_from_to(organ, ct_1mm, order=0).dataobj).astype(bool)
    x = ct_1mm.get_fdata(dtype=np.float32)
    np.clip(x, 80, 220, out=x)
    slice_bbox, = ndimage.find_objects(liver, max_label=1)
    probs = np.zeros(x.shape, dtype=np.float32)
    x_pad = np.pad(x, [(0, (-n) % PATCH) for n in x.shape], mode='edge')
    del x
    ranges = [range(s.start // PATCH * PATCH, s.stop, PATCH) for s in slice_bbox]
    positions = list(itertools.product(*ranges))
    n_tiles = 0
    for point in positions:
        block = tuple(slice(p, p + PATCH) for p in point)
        support = liver[block]
        if not support.any():
            continue
        n_tiles += 1
        patch = torch.from_numpy(np.ascontiguousarray(x_pad[block]))[None, None].to(model.device)
        probability = model(patch)[0, 1].cpu().numpy()
        valid = tuple(slice(0, n) for n in support.shape)
        probs[block] = probability[valid] * support
    del x_pad
    probabilities = np.asanyarray(resample_from_to(nib.Nifti1Image(probs, ct_1mm.affine), ct,
                                                  order=1).dataobj)
    native_organ = np.asanyarray(organ.dataobj).astype(bool)
    probabilities[~native_organ] = 0
    assert np.isfinite(probabilities).all() and 0 <= probabilities.min() <= probabilities.max() <= 1
    segmented = (probabilities >= .5).astype('uint8')
    files = [ROOT / f'{case}-prob.nii.gz', ROOT / f'{case}-vessel.nii.gz']
    write_image(probabilities, ct, files[0])
    write_image(segmented, ct, files[1])
    for f in files:
        out = nib.load(f)
        assert out.shape == ct.shape and np.array_equal(out.affine, ct.affine)
    vox_ml = abs(np.linalg.det(ct.affine[:3, :3])) / 1000
    n_liver = int(np.count_nonzero(native_organ))
    n_vessel = int(segmented.sum())
    info = dict(case=case, shape=ct.shape, affine=ct.affine.tolist(), spacing_mm=ct.header.get_zooms()[:3],
                network_tiles=n_tiles, vessel_voxels=n_vessel, liver_voxels=n_liver,
                vessel_ml=n_vessel * vox_ml, liver_ml=n_liver * vox_ml, vessel_fraction=n_vessel / n_liver,
                prob_range=[float(probabilities.min()), float(probabilities.max())],
                soft_sum_ml=float(probabilities.sum(dtype=np.float64)*vox_ml),
                exact_native_grid=True, outside_liver_positive=0,
                sha256={str(f):sha(f) for f in [ct_path, mask_path, WEIGHTS, *files]})
    path = ROOT / f'{case}-qc.json'
    path.write_text(json.dumps(info, indent=2, default=float) + '\n')
    print(case, n_tiles, n_vessel, round(info['vessel_ml'],2), round(info['vessel_fraction'],4), flush=True)


if __name__ == '__main__':
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print('device',device, flush=True)
    model = VesselUNet(device)
    with torch.inference_mode():
        for item in sys.argv[1:]:
            print('start', item, flush=True)
            run(item, model)

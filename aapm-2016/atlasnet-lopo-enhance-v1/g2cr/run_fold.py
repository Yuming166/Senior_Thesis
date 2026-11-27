"""Full fixed-budget G²CR-FPN leave-one-patient-out training and whole-volume inference."""
import argparse
import contextlib
import datetime
import fcntl
import hashlib
import json
import math
import os
import time
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
from torch.nn import functional as F

from g2_model import ROOT, SOURCE, make_model

DATA = ROOT.parent.parent
LD = DATA / 'detectors-v1/ct'
ND = DATA / 'detectors-full-v1/ct'
IDS = tuple(sorted(f.stem for f in LD.glob('L*.nii')))
assert len(IDS) == 10 and set(IDS) == {f.stem for f in ND.glob('L*.nii')}
SOURCE_COMMIT = 'a9973e0eb37f98f7084c310539f774390b892ab8'
EPOCHS, BATCH, SEED = 200, 16, 42


def sha(path):
    with path.open('rb') as src:
        return hashlib.file_digest(src, 'sha256').hexdigest()


def timestamp():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def write_json(path, payload):
    tmp = path.with_suffix('.tmp.json')
    tmp.write_text(json.dumps(payload, sort_keys=True, indent=2) + '\n')
    os.replace(tmp, path)


def save_torch(path, state):
    tmp = path.with_suffix('.tmp.pt')
    torch.save(state, tmp)
    os.replace(tmp, path)


def normalized_slices(path):
    img = nib.load(path)
    assert img.shape[:2] == (512, 512) and nib.aff2axcodes(img.affine) == ('L', 'P', 'S')
    # Native NIfTI (column,row,z) -> DICOM axial tensor (z,1,row,column).
    # Mean pooling over 2x2 pixels implements OpenCV INTER_AREA at exactly 2:1.
    chunks = []
    for start in range(0, img.shape[2], 24):
        volume = np.asarray(img.dataobj[:, :, start:start+24], dtype=np.float32)
        t = torch.from_numpy(volume.transpose(2, 1, 0).copy()).unsqueeze(1)
        chunks.append(F.avg_pool2d((t + 1024.) / 4096., 2))
    frames = torch.cat(chunks)
    if not torch.isfinite(frames).all():
        raise ValueError(f'Non-finite CT values: {path}')
    return img, frames


def protocol_for(held):
    patients = [p for p in IDS if p != held]
    paths = [LD / (p + '.nii') for p in IDS]
    paths += [ND / (p + '.nii') for p in patients]
    code = [ROOT / 'g2_model.py', ROOT / 'run_fold.py', SOURCE / 'config/FPN.yaml']
    code += sorted((SOURCE / 'src/model').glob('*.py'))
    return {
        'method': 'G2CR-FPN', 'source': 'https://github.com/liz109/G2CR-FPN',
        'source_commit': SOURCE_COMMIT, 'held_out': held, 'train_patients': patients,
        'epochs': EPOCHS, 'batch_size': BATCH, 'seed': SEED,
        'loss': 'MSE, full normalized image', 'precision': 'float32',
        'optimizer': 'Adam, lr=0.001, betas=(0.9,0.999), AMSGrad, weight_decay=0.0001',
        'lr_schedule': 'half every 3000 optimizer updates (paper)', 'input_size': [256, 256],
        'selection': 'fixed final epoch, no held-out full-dose images or lesion labels',
        'native_HU': 'Unclipped (HU+1024)/4096; area resize input and paired target to 256; bilinear align_corners=False back to 512 for AtlasNet',
        'input_sha256': {str(p.relative_to(DATA)): sha(p) for p in paths},
        'code_sha256': {str(p.relative_to(ROOT)): sha(p) for p in code},
    }


def train(held, patients, folder, signature, offload):
    x_chunks, y_chunks = [], []
    for p in patients:
        li, x = normalized_slices(LD / (p + '.nii'))
        hi, y = normalized_slices(ND / (p + '.nii'))
        if li.shape != hi.shape or not np.array_equal(li.affine, hi.affine):
            raise ValueError(f'Paired geometry mismatch: {p}')
        x_chunks.append(x)
        y_chunks.append(y)
    xx, yy = torch.cat(x_chunks), torch.cat(y_chunks)
    del x_chunks, y_chunks
    n_steps = math.ceil(len(xx) / BATCH)
    torch.manual_seed(SEED)
    net = make_model().cuda()
    opt = torch.optim.Adam(net.parameters(), lr=.001, weight_decay=.0001,
                           amsgrad=True, foreach=False)
    start = 0
    latest = folder / 'resume.pt'
    if latest.exists():
        state = torch.load(latest, map_location='cpu', weights_only=True)
        assert state['signature'] == signature
        net.load_state_dict(state['model'])
        opt.load_state_dict(state['optimizer'])
        start = state['next_step']
        del state
    log = folder / 'progress.json'
    print(timestamp(), held, 'slices', len(xx), 'updates', n_steps * EPOCHS,
          'resume_from', start, flush=True)
    net.train()
    for epoch in range(start // n_steps, EPOCHS):
        gen = torch.Generator().manual_seed(SEED + epoch)
        batches = torch.randperm(len(xx), generator=gen).split(BATCH)
        for j in range(max(0, start - epoch*n_steps), n_steps):
            step = epoch*n_steps + j + 1
            opt.param_groups[0]['lr'] = .001 * (.5 ** ((step-1) // 3000))
            opt.zero_grad(set_to_none=True)
            ids = batches[j]
            x, y = xx[ids].cuda(), yy[ids].cuda()
            # Exact FP32 activations saved on host; the batch and BN statistics stay intact.
            storage = torch.autograd.graph.save_on_cpu(pin_memory=True) if offload else contextlib.nullcontext()
            with storage:
                out = net(x)
                loss = F.mse_loss(out, y)
            if not torch.isfinite(loss).item():
                raise ArithmeticError(f'Nonfinite loss at {held} update {step}')
            loss.backward()
            opt.step()
            if step <= 5 or step % 10 == 0 or j+1 == n_steps:
                progress = {'held_out': held, 'step': step, 'total_steps': EPOCHS*n_steps,
                            'epoch': epoch+1, 'batch_in_epoch': j+1, 'batches_per_epoch': n_steps,
                            'batch_loss': float(loss.detach()), 'updated_utc': timestamp(),
                            'gpu': os.environ.get('CUDA_VISIBLE_DEVICES')}
                write_json(log, progress)
                if step <= 5 or j+1 == n_steps:
                    print(json.dumps(progress), flush=True)
            if step == 5 or step % 100 == 0 or j+1 == n_steps:
                save_torch(latest, {'signature': signature, 'next_step': step,
                                    'model': net.state_dict(), 'optimizer': opt.state_dict()})
    save_torch(folder / 'weights.pt', {'signature': signature, 'model': net.state_dict()})
    return net


def export(held, net, folder, spec, signature):
    filename = LD / (held + '.nii')
    img, x = normalized_slices(filename)
    net.eval()
    outputs = []
    with torch.inference_mode():
        for batch in x.split(4):
            pred = net(batch.cuda())
            hu = F.interpolate(pred * 4096. - 1024., size=(512,512), mode='bilinear',
                               align_corners=False).cpu().squeeze(1).numpy()
            if not np.isfinite(hu).all():
                raise ArithmeticError(f'Nonfinite output in {held}')
            outputs.append(hu)
    arr = np.concatenate(outputs).transpose(2,1,0)
    header = img.header.copy()
    header.set_data_dtype(np.float32)
    native = nib.Nifti1Image(arr, img.affine, header)
    for getter, setter in ((img.get_qform, native.set_qform), (img.get_sform, native.set_sform)):
        affine, code = getter(coded=True)
        setter(affine, int(code))
    ct = ROOT / 'ct'
    ct.mkdir(exist_ok=True)
    temp = ct / ('.' + held + '.tmp.nii')
    out = ct / (held + '.nii')
    nib.save(native, temp)
    check = nib.load(temp)
    assert check.shape == img.shape and np.allclose(check.affine, img.affine)
    assert check.get_data_dtype() == np.float32
    os.replace(temp, out)
    write_json(ct / (held + '.json'), {
        'held_out': held, 'train_patients': spec['train_patients'], 'epochs': EPOCHS,
        'shape': img.shape, 'volume_sha256': sha(out), 'checkpoint_sha256': sha(folder / 'weights.pt'),
        'protocol_sha256': signature, 'provenance': str(folder / 'protocol.json'),
        'input_sha256': sha(filename), 'finished_utc': timestamp(),
    })


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('patient', choices=IDS)
    parser.add_argument('--no-offload', action='store_true')
    parser.add_argument('--gpu-memory-gib', type=float, default=6.0)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    total = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(min(args.gpu_memory_gib*2**30/total, .98))
    folder = ROOT / 'folds' / args.patient
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / 'run.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit(75)
        held = args.patient
        spec = protocol_for(held)
        manifest = folder / 'protocol.json'
        if manifest.exists():
            if spec != json.loads(manifest.read_text()):
                raise RuntimeError('Saved fold protocol differs; do not overwrite this experiment')
        else:
            write_json(manifest, spec)
        signature = sha(manifest)
        marker = ROOT / 'ct' / (held + '.json')
        if marker.exists():
            previous = json.loads(marker.read_text())
            assert previous['protocol_sha256'] == signature
            assert previous['volume_sha256'] == sha(marker.with_suffix('.nii'))
            return
        if (folder / 'weights.pt').exists():
            state = torch.load(folder / 'weights.pt', weights_only=True, map_location='cpu')
            assert state['signature'] == signature
            net = make_model().cuda()
            net.load_state_dict(state['model'])
            del state
        else:
            net = train(held, spec['train_patients'], folder, signature, not args.no_offload)
        export(held, net, folder, spec, signature)


if __name__ == '__main__':
    main()

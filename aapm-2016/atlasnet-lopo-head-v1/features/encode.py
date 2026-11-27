"""Encode each point independently with the frozen AtlasNet image encoder."""
import argparse
from collections import defaultdict
from datetime import datetime, timezone
import importlib.metadata as metadata
import json
import os
from pathlib import Path
import time

os.environ['nnUNet_compile'] = 'false'
import numpy as np
import torch
import torch.nn.functional as F
from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
from prepare_crops import CANDIDATES, CROP, CT, HERE, MODEL, RULES, SITES, WORK, load_points, sha


def write_json(path,data):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data,indent=2,sort_keys=True)+'\n')
    tmp.replace(path)


def exact_encoder_state(net,checkpoint):
    encoder_state = net.encoder.state_dict()
    for key,tensor in encoder_state.items():
        expected = checkpoint['encoder.'+key]
        assert tensor.dtype == expected.dtype and torch.equal(tensor.detach().cpu(),expected),key
    return len(encoder_state)


def direction_grid(center, spacing, slice_spacing, stride, shape, device):
    # Tensor spatial order Z,Y,X; grid_sample expects X,Y,Z for each location.
    z_offsets = np.repeat([-1.,0.,1.],2) + np.tile([-.25,.25],3)
    z = center[0] + z_offsets*slice_spacing/spacing[0]
    y = center[1] + np.arange(-8.,9.)/spacing[1]
    x = center[2] + np.arange(-8.,9.)/spacing[2]
    coords = np.array(np.meshgrid(z,y,x,indexing='ij')).transpose(1,2,3,0)/stride
    assert (coords >= 0).all() and (coords <= np.array(shape)-1).all()
    normalized = 2*coords/(np.array(shape)-1)-1
    return torch.tensor(normalized[...,::-1].copy(),dtype=torch.float32,device=device)[None]


@torch.inference_mode()
def encode_one(stem,stages,pt,audit,device):
    path = WORK / pt['patch']
    assert sha(path) == pt['patch_sha256']
    data = torch.from_numpy(np.load(path,allow_pickle=False))[None].to(device)
    h = stem(data)
    parts = []
    rms = []
    for s,stage in enumerate(stages):
        h = stage(h)
        stride = RULES['nominal_stage_stride_zyx'][s]
        channels = RULES['stage_channels'][s]
        assert h.shape[1] == channels and list(h.shape[2:]) == list(CROP//stride)
        grid = direction_grid(pt['fractional_center_in_patch_zyx'],audit['effective_spacing_zyx_mm'],
                              audit['interval_between_native_slices_mm'],stride,h.shape[2:],device)
        sampled = F.grid_sample(h,grid,mode='bilinear',padding_mode='zeros',align_corners=True)
        slabs = sampled.reshape(1,channels,3,2,17,17).mean(dim=(3,4,5))[0].T.cpu().numpy().copy()
        rms.extend(np.sqrt(np.mean(np.diff(slabs,axis=0)**2,axis=1)).tolist())
        parts.append(slabs.reshape(-1))
    result = np.concatenate(parts)
    assert result.shape == (672,) and np.isfinite(result).all() and np.min(rms)>0
    return result,rms


def bundle(output,rows,idfield,vectors,audits,pt_key,common,repeats):
    ids = [row[idfield] for row in rows]
    x = np.stack([vectors[sid][0] for sid in ids])
    assert x.dtype == np.float32 and len(np.unique(x,axis=0)) == len(ids)
    rms = np.array([vectors[sid][1] for sid in ids]).reshape(len(ids),3,2)
    pids = np.array([row['pid'] for row in rows])
    assert set(pids) == {pid for pid,audit in audits.items() if audit[pt_key]}
    provenance = {}
    for pid,audit in audits.items():
        geometry = {k:v for k,v in audit.items() if k not in ('candidate_points','training_points')}
        geometry['points'] = [{k:v for k,v in p.items() if k!='patch'} for p in audit[pt_key]]
        provenance[pid] = geometry
    write_json(output/'geometry.json',provenance)
    path = output/'embeddings.npz'
    with (output/'embeddings.tmp').open('wb') as handle:
        np.savez_compressed(handle,**{idfield+'s':np.array(ids), 'pids':pids,'X':x})
    (output/'embeddings.tmp').replace(path)
    with np.load(path,allow_pickle=False) as reload:
        assert reload[idfield+'s'].dtype.kind == 'U'
        assert np.array_equal(reload['X'],x) and reload[idfield+'s'].tolist() == ids
    manifest = dict(common,
        completed_utc=datetime.now(timezone.utc).isoformat(),geometry_sha256=sha(output/'geometry.json'),
        embeddings_sha256=sha(path),count=len(ids),n_patients=len(set(pids)),shape=list(x.shape),dtype='float32',
        id_key=idfield+'s',input_points_file=str(CANDIDATES if idfield=='candidate_id' else SITES),
        input_points_sha256=sha(CANDIDATES if idfield=='candidate_id' else SITES),
        output_order='same as source point table',all_finite=True,all_feature_rows_distinct=True,
        axial_differences=dict(metric='per-row pooled-channel RMS difference of neighboring slab pairs',
            stage_order=[0,1,2],pair_order=['inferior_center','center_superior'],
            min_across_rows=rms.min(axis=0).tolist(),median_across_rows=np.median(rms,axis=0).tolist(),
            all_nonzero=bool((rms>0).all())),
        replay=repeats)
    write_json(output/'frozen.json',manifest)
    return manifest


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--device',default='cpu')
    args=parser.parse_args()
    device = torch.device(args.device)
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    if device.type=='cuda':
        torch.cuda.set_per_process_memory_fraction(2.5*2**30/torch.cuda.get_device_properties(device).total_memory,device)
    checkpoint = MODEL/'fold_all'/'checkpoint_final.pth'
    checkpoint_sha = sha(checkpoint)
    assert checkpoint_sha == RULES['checkpoint_sha256']
    predictor = nnUNetPredictor(device=torch.device('cpu'),verbose=False,allow_tqdm=False,
                               perform_everything_on_device=False)
    predictor.initialize_from_trained_model_folder(str(MODEL),['all'],'checkpoint_final.pth')
    assert len(predictor.list_of_parameters)==1
    state = predictor.list_of_parameters[0]
    network=predictor.network
    result=network.load_state_dict(state,strict=True)
    assert not result.missing_keys and not result.unexpected_keys
    network.requires_grad_(False).eval()
    n_encoder=exact_encoder_state(network,state)
    stem=network.encoder.stem.to(device)
    stages=[network.encoder.stages[i].to(device) for i in RULES['stages']]
    assert all(not item.training for mod in [stem,*stages] for item in mod.modules())
    assert all(not p.requires_grad for p in network.parameters())
    cfg=predictor.configuration_manager
    common=dict(feature_version=RULES['version'],rule_file=str(HERE/'rules.json'),
        rules_sha256=sha(HERE/'rules.json'),
        code_sha256={p.name:sha(p) for p in [HERE/'prepare_crops.py',HERE/'encode.py',HERE/'prepare_all.sh']},
        checkpoint_file=str(checkpoint),checkpoint_sha256=checkpoint_sha,
        plans_sha256=sha(MODEL/'plans.json'),dataset_descriptor_sha256=sha(MODEL/'dataset.json'),
        checkpoint_trainer_name=predictor.trainer_name,configuration='3d_fullres',
        network_architecture=f'{type(network).__module__}.{type(network).__name__}',
        encoder_architecture=f'{type(network.encoder).__module__}.{type(network.encoder).__name__}',
        architecture_plan=cfg.configuration['architecture'],feature_columns=RULES['layout'],
        stage_channel_counts=RULES['stage_channels'],stage_indices=RULES['stages'],
        native_slice_centers_mm_relative=[-2.,0.,2.],native_slice_slab_sample_offsets_mm=[-.5,.5],
        whole_image_preprocessing='official nnU-Net 3d_fullres run_case, no segmentation file',
        crop_shape_zyx_mm=CROP.tolist(),ROI_grid_offsets_in_plane_mm=list(range(-8,9)),
        devices=dict(compute=str(device),GPU=torch.cuda.get_device_name(device) if device.type=='cuda' else None,
                     precision='float32, TF32 disabled, deterministic cuDNN',torch_cuda=torch.version.cuda),
        software={pkg:metadata.version(pkg) for pkg in ('nnunetv2','torch','dynamic-network-architectures','numpy','scipy','scikit-image','nibabel')},
        weights_validation=dict(full_network_strict_load=True,full_state_dict_entries=len(state),
            full_encoder_state_entries_compared=n_encoder,exact_match_before_forward=True,
            inference_mode=True,evaluation_mode=True,frozen_parameter_tensors=len(list(network.parameters()))))
    print(datetime.now(timezone.utc),'all encoder states verified:',n_encoder,flush=True)
    crows=load_points(CANDIDATES,'candidate_id')
    arows=load_points(SITES,'site_id')
    assert len(crows)==50 and len(arows)==31
    assert set(r['candidate_id'] for r in crows).isdisjoint(r['site_id'] for r in arows)
    pids=sorted(set(r['pid'] for r in crows))
    assert len(pids)==10
    audits={}
    cand={}
    aux={}
    # Encode candidates independently first. Revisit all candidate patches after auxiliary encoding.
    for pid in pids:
        receipt=WORK/(pid+'.json')
        start=time.monotonic()
        while not receipt.is_file():
            if time.monotonic()-start > 900: raise TimeoutError(receipt)
            time.sleep(1)
        audit=json.loads(receipt.read_text())
        audits[pid]=audit
        for pt in audit['candidate_points']:
            cand[pt['id']]=encode_one(stem,stages,pt,audit,device)
        print(datetime.now(timezone.utc),pid,'candidate rows complete',flush=True)
    for pid in pids:
        audit=audits[pid]
        for pt in audit['training_points']:
            aux[pt['id']]=encode_one(stem,stages,pt,audit,device)
    for pid in reversed(pids):
        audit=audits[pid]
        for pt in reversed(audit['candidate_points']):
            replay,_=encode_one(stem,stages,pt,audit,device)
            assert np.array_equal(replay,cand[pt['id']][0]), pt['id']
    assert exact_encoder_state(network,state)==n_encoder
    common['weights_validation']['exact_match_after_forward']=True
    crecord=dict(method='all candidate patches repeated in reverse order after independent auxiliary passes',
                 n=50,bitwise_identical=True)
    cmani=bundle(HERE,crows,'candidate_id',cand,audits,'candidate_points',common,crecord)
    amani=bundle(SITES.parent,arows,'site_id',aux,audits,'training_points',common,
                 dict(method='independent individual forward in evaluation mode',candidate_independence_verified=True))
    print('READY',cmani['embeddings_sha256'],amani['embeddings_sha256'],flush=True)

if __name__=='__main__':
    main()

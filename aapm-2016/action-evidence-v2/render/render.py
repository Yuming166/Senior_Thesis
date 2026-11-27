"""Matched counterfactual diffusion renders and blind observations; XY uses native voxel array ordering."""
from pathlib import Path
import argparse
import csv
import hashlib
import json
import os
import sys
import zlib

import numpy as np
import torch

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
sys.path.insert(0, str(ROOT/'action-audit-v1/location'))
sys.path.insert(0, str(ROOT/'feedback-study-v2/model'))
from audit import blind_pairs
import strong
import topology

PRIMARY_SEED = 'loc-evidence-v2-paired-primary-1'
REPEAT_SEED = 'loc-evidence-v2-paired-repeat-2'
GRID_X, GRID_Y = np.mgrid[:65,:65]


def propose(center, spacing):
    response = topology.filt(center,3.6,*spacing) - topology.filt(center,1.15,*spacing)
    proposals = np.full((len(center),3,2,2),-1,dtype=np.int16)
    for s, m in enumerate(response):
        for k, pair in enumerate(blind_pairs(m, spacing)[:3]):
            proposals[s,k] = pair
    return proposals


def weight_for(pairs, spacing):
    sx, sy = spacing
    # Invalid pairs have a masked weight map and never become selectable.
    x = pairs[:,:,0,None,None]
    y = pairs[:,:,1,None,None]
    d = np.hypot((GRID_X-x)*sx, (GRID_Y-y)*sy).min(axis=1)
    taper = .5 + .5*np.cos(np.pi*np.clip((d-4)/3,0,1))
    weights = .30*np.exp(-.5*(d/3.5)**2)*taper
    weights[(pairs<0).any(axis=(1,2))]=0
    return weights[:,None].astype(np.float32), d


def render_site(model, input_ct, site, spacing, device, salt=PRIMARY_SEED):
    panels = torch.as_tensor(np.ascontiguousarray(input_ct), device=device)
    n=len(panels)
    rng=np.random.default_rng(zlib.crc32((site+'::'+salt).encode()))
    noise=torch.as_tensor(rng.standard_normal((1,1,65,65)).astype(np.float32),device=device).expand(n,-1,-1,-1)
    props=propose(input_ct[:,1],spacing)
    valid=(props>=0).all(axis=(2,3))
    imgs=np.empty((n,4,65,65),np.float32)
    imgs[:,0]=strong.synth(model,panels,noise)[:,0].cpu().numpy()
    distances=np.empty((n,3,65,65),np.float32)
    for k in range(3):
        weights, distances[:,k] = weight_for(props[:,k],spacing)
        imgs[:,k+1]=strong.synth(model,panels,noise,center=torch.as_tensor(weights,device=device))[:,0].cpu().numpy()
    mask=np.hypot(topology.ix*spacing[0],topology.iy*spacing[1])<=12
    scores, p, q=topology.judge(imgs.reshape(-1,65,65),*spacing,mask)
    coords=np.stack((p,q),axis=1).reshape(n,4,2,2).astype(np.int16)
    scores=scores.reshape(n,4)
    scores[:,1:][~valid]=np.nan
    coords[:,1:][~valid]=-1
    imgs[:,1:][~valid]=np.nan
    return props,valid,scores,coords,imgs,distances


def file_hash(path):
    return hashlib.file_digest(path.open('rb'),'sha256').hexdigest()


def run(scene_path,device,tag):
    with np.load(scene_path,allow_pickle=False) as npz:
        volumes=npz['vols']
        metadata={key:npz[key] for key in ('case','site','sx','sy','conditions')}
    cases, sites=metadata['case'].astype(str),metadata['site'].astype(str)
    conditions=list(metadata['conditions'].astype(str))
    n,ns=volumes.shape[:2]
    assert volumes.shape==(n,ns,3,65,65) and len(set(sites))==n
    assert 'nodules' in conditions and 'vessel' in conditions
    ni,vi=conditions.index('nodules'),conditions.index('vessel')
    store = {
        'proposal':np.empty((n,ns,3,2,2),np.int16), 'valid':np.empty((n,ns,3),bool),
        'score':np.empty((n,ns,4),np.float64), 'xy':np.empty((n,ns,4,2,2),np.int16)
    }
    folder=OUT if tag=='primary' else OUT/'seed2'
    folder.mkdir(exist_ok=True)
    images=(np.lib.format.open_memmap(folder/'images.partial.npy',mode='w+',dtype=np.float32,shape=(n,ns,4,65,65))
            if tag=='primary' else None)
    qa=[]
    salt=PRIMARY_SEED if tag=='primary' else REPEAT_SEED
    for case in sorted(set(cases)):
        model=strong.load_for(case,device)
        for i in np.flatnonzero(cases==case):
            spacing=np.array([float(metadata['sx'][i]),float(metadata['sy'][i])])
            props,valid,scores,coords,imgs,dist=render_site(model,volumes[i],sites[i],spacing,device,salt)
            for key,v in zip(store,(props,valid,scores,coords)):
                store[key][i]=v
            assert np.all(np.isfinite(imgs[:,0])) and np.all(np.isfinite(imgs[:,1:]).all(axis=(-1,-2))==valid)
            if images is not None:
                images[i]=imgs
            equal=np.array_equal(volumes[i,ni,1],volumes[i,vi,1])
            if equal:
                assert np.array_equal(props[ni],props[vi])
            change=np.abs(imgs[:,1:]-imgs[:,:1])
            flat=lambda outside:change[(dist>outside)&valid[:,:,None,None]]
            peak=lambda values: round(float(np.max(values,initial=0.)),4)
            qa.append(dict(case=case,site=sites[i],equal_center=int(equal),equal_proposal=int(np.array_equal(props[ni],props[vi])),
                           valid_actions=valid.sum(),altered_over01HU=int(np.sum(change>.1)),
                           max_all_HU=peak(change[valid]),
                           max_beyond7_HU=peak(flat(7)),max_beyond12_HU=peak(flat(12)),
                           mean_beyond7_HU=round(float(np.mean(flat(7))),6) if valid.any() else 0.,
                           max_beyond20_HU=peak(flat(20))))
        print(case, 'complete',flush=True)
    assert np.all(np.isfinite(store['score'][:,:,0])) and np.all(np.isfinite(store['score'][:,:,1:])==store['valid'])
    if images is not None:
        images.flush()
        del images
        (folder/'images.partial.npy').replace(folder/'images.npy')
    with (folder/'render_qc.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(qa[0]));w.writeheader();w.writerows(qa)
    with (folder/'outcomes.partial.npz').open('wb') as f:
        np.savez_compressed(f,**metadata,**store,seed=np.array(salt))
    (folder/'outcomes.partial.npz').replace(folder/'outcomes.npz')
    summary=dict(scenes=n*ns,actions=int(store['valid'].sum()+n*ns),patients=len(set(cases)),conditions=conditions,
                 all_center_equal=sum(r['equal_center'] for r in qa), equal_proposals=sum(r['equal_proposal'] for r in qa),
                 max_change_HU=max(r['max_all_HU'] for r in qa),max_beyond7_HU=max(r['max_beyond7_HU'] for r in qa),
                 max_beyond12_HU=max(r['max_beyond12_HU'] for r in qa),max_beyond20_HU=max(r['max_beyond20_HU'] for r in qa),
                 avg_beyond7_HU=round(float(np.mean([r['mean_beyond7_HU'] for r in qa])),6),
                 scene_hash=file_hash(scene_path),result_hash=file_hash(folder/'outcomes.npz'),salt=salt)
    (folder/'quality.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2))
    print(summary,flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--scenes',type=Path,default=OUT.parent/'data/scenes.npz')
    ap.add_argument('--device',default='cuda:3' if torch.cuda.is_available() else 'cpu')
    ap.add_argument('--tag',choices=['primary','repeat'],default='primary')
    args=ap.parse_args()
    torch.set_num_threads(2)
    if args.device.startswith('cuda:'):
        torch.cuda.set_per_process_memory_fraction(.09,device=args.device)
    run(args.scenes,args.device,args.tag)

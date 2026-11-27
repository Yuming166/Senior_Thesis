"""Same frozen model, sites, geometry, four-draw actions, reviewer and judge; resample the noise and standard arm draw."""
import csv
import os
import sys
import time
import zlib
from pathlib import Path
import numpy as np
import torch

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
sys.path.extend([str(ROOT/'feedback-study-v2/topology'), str(ROOT/'feedback-study-v2/model')])
import topology as t
import strong
NEW_SUFFIX = '20261121-replay-one'
ORIGINAL_SUFFIX = '8818'

def run_site(model, device, site, sx, sy, nsite, observed, suffix, return_views=False):
    signals, targets, _, _ = t.synthsignals(site,sx,sy,nsite)
    volumes = observed[None] + signals
    block = torch.from_numpy(volumes).to(device)
    roi = np.hypot(t.ix*sx,t.iy*sy) <= 12
    rng = np.random.default_rng(zlib.crc32((site+suffix).encode()))
    seeds = [torch.as_tensor(rng.standard_normal((1,1,65,65)).astype(np.float32),device=device).expand(len(t.types),-1,-1,-1) for _ in range(4)]
    def generate(noise, weights=None):
        return strong.synth(model, block, noise, center=weights)[:,0].float().cpu().numpy()
    neutral = [generate(noise) for noise in seeds]
    draw_idx = int(rng.integers(4))
    directed = neutral[0]
    for k in (1,2,3):
        score, center, _ = t.review(directed,volumes,sx,sy,roi)
        radius = np.hypot((t.px[None]-center[:,0,None,None])*sx, (t.py[None]-center[:,1,None,None])*sy)
        weights = torch.tensor(.3*np.exp(-.5*(radius/3.5)**2),dtype=torch.float32,device=device)[:,None]
        proposal = generate(seeds[k], weights)
        next_score, _, _ = t.review(proposal, volumes, sx, sy, roi)
        directed = np.where((next_score>score)[:,None,None],proposal,directed)
    if return_views:
        return targets, volumes[:,1], neutral[draw_idx], directed
    rows=[]
    for name, version in [('random',neutral[draw_idx]),('feedback',directed)]:
        score, p, q = t.judge(version,sx,sy,roi)
        for j, cond in enumerate(t.types):
            distance = np.linalg.norm((np.stack([p[j],q[j]])[:,None]-targets[None])*[sx,sy],axis=2)
            error = min(max(distance[0,0],distance[1,1]), max(distance[0,1],distance[1,0]))
            rows.append({'site':site,'scenario':cond,'strategy':name,'draw_index':draw_idx,'score':round(float(score[j]),5),'error_mm':round(float(error),5),'found':int(score[j]>-99 and error<=3.5)})
    return rows

def main():
    torch.set_num_threads(2)
    device=os.environ.get('REPLAY_DEVICE','cuda:0')
    if 'cuda' in device: torch.cuda.set_per_process_memory_fraction(.09)
    baseline={}
    with (ROOT/'feedback-study-v2/topology/all-pair-locations.csv').open(encoding='utf-8-sig') as f:
        for r in csv.DictReader(f):baseline[r['site'],r['scenario'],r['strategy']]=r
    cases = sorted(set(t.bg['case']))
    calibration=[]
    allrows=[]
    for case in cases:
        tic=time.time()
        model=strong.load_for(case,device)
        for nsite,idx in enumerate(np.flatnonzero(t.bg['case']==case)):
            site=str(t.bg['site'][idx])
            args=(model,device,site,float(t.bg['sx'][idx]),float(t.bg['sy'][idx]),nsite,t.bg['q'][idx])
            if nsite==0:
                for rec in run_site(*args,ORIGINAL_SUFFIX):
                    r=baseline[site,rec['scenario'],rec['strategy']]
                    calibration.append({'case':case,**rec,'error_score':round(abs(rec['score']-float(r['score'])),6),'found_agrees':int(rec['found']==int(r['found']))})
            allrows.extend({'case':case,**r} for r in run_site(*args, NEW_SUFFIX))
        print(case,round(time.time()-tic,2),flush=True)
    t.dump(OUT/'原种子复现校验.csv',calibration)
    t.dump(OUT/'第二种子原始评分.csv',allrows)
    assert len(allrows)==2400 and max(r['error_score'] for r in calibration)<.01 and all(r['found_agrees'] for r in calibration)
if __name__=='__main__':main()

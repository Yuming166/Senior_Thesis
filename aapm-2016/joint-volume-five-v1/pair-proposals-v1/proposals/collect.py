"""Generate nested pair proposals without access to true locations or outcomes."""
from pathlib import Path
import argparse
import os
import sys

import numpy as np
from scipy.ndimage import maximum_filter

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT/"reader"))
from legacy_features import features, maps, responses, track
from read_five import NEAR, OUTER

DEPTH = 10
RUNS = [('primary', mode) for mode in ('standard','uncoupled','joint')] + [('repeat','uncoupled'),('repeat','joint'),('fixed','raw')]


def peak_pairs(points, scores, sp):
    i,j = np.triu_indices(len(points), k=1)
    distances = np.linalg.norm((points[i]-points[j]) * sp, axis=1)
    ok = (distances >= 3.4) & (distances <= 16.)
    i, j = i[ok], j[ok]
    weak = np.minimum(scores[i], scores[j])
    strong = np.maximum(scores[i], scores[j])
    order = np.lexsort((j,i,-strong,-weak))
    return np.column_stack((i[order],j[order])), weak[order]


def proposal_map(r, sp):
    x,y = np.ogrid[:65,:65]
    roi = np.hypot((x-32)*sp[0],(y-32)*sp[1]) <= 12
    positive = roi & (r > 1.e-6) & (r >= maximum_filter(r,size=3))
    peaks = np.argwhere(positive)
    return peaks, r[positive]


def candidate_features(near, outer, xy, score, sp):
    central, neighbor, change = features(near, *xy, sp)
    vector = np.r_[central, neighbor, change, track(near[0],xy,sp), score]
    _, farther, outer_change = features(outer, *xy, sp)
    return np.r_[vector, farther, outer_change, track(outer[0],xy,sp)]


def collect(seed, mode):
    with np.load(ROOT/'data/input.npz') as file:
        sp = np.c_[file['sx'],file['sy']]
        sites = file['site']
        if mode == 'raw':
            image = file['vols'][:,:,1:-1]
    if mode != 'raw':
        image = np.load(ROOT/'render'/seed/(mode+'.npy'), mmap_mode='r')
    coords = np.full((240,3,DEPTH,2,2),-1,dtype='int16')
    vectors = np.zeros((240,3,DEPTH,55),dtype='float64')
    valid = np.zeros((240,3,DEPTH),dtype=bool)
    supports = np.zeros((240,3,65,65),dtype='float64')
    for i in range(240):
        for c in range(3):
            scan = image[i,c]
            r = np.average(responses(scan, sp[i]),axis=0,weights=[1,2,4,2,1])
            points, values = proposal_map(r, sp[i])
            supports[i,c,points[:,0],points[:,1]]=values
            pairs, strengths = peak_pairs(points,values,sp[i])
            m = maps(scan,sp[i])
            near, outer = [plane[NEAR] for plane in m], [plane[OUTER] for plane in m]
            for k,(indices,strength) in enumerate(zip(pairs[:DEPTH],strengths[:DEPTH],strict=True)):
                xy = points[indices]
                coords[i,c,k]=xy
                vectors[i,c,k]=candidate_features(near,outer,xy,strength,sp[i])
                valid[i,c,k]=True
    with np.load(ROOT/'reader'/f'obs_{seed}_{mode}.npz') as old:
        np.testing.assert_array_equal(sites,old['sites'])
        np.testing.assert_array_equal(coords[:,:,0],old['coords'][:,:,0])
        np.testing.assert_array_equal(vectors[:,:,0],old['volume'])
    assert np.isfinite(vectors).all()
    for target, data in [(HERE/f'{seed}_{mode}_peaks.npz',{'peaks':supports}),
                         (HERE/f'{seed}_{mode}.npz',dict(coords=coords,features=vectors,valid=valid,sites=sites))]:
        tmp=target.with_suffix('.partial.npz')
        np.savez_compressed(tmp,**data)
        tmp.replace(target)
    print(seed,mode,'verified against original top1', flush=True)


if __name__ == '__main__':
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(max_workers=len(RUNS)) as pool:
        futures = [pool.submit(collect, seed, mode) for seed,mode in RUNS]
        for f in futures:
            f.result()

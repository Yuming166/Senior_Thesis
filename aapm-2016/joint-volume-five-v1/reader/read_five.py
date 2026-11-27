"""Extract blind candidate pairs and descriptors from 65x65 five-slice crops."""
import argparse
import os
from pathlib import Path
import numpy as np
from legacy_features import features, localize, maps, responses, track

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
READERS = ('volume', 'inner3')
DIMS = (55, 33)
NEAR = [1, 2, 3]
OUTER = [0, 2, 4]

def output_path(seed, mode):
    return HERE / f"obs_{seed}_{mode}.npz"

def analyze(image, spacing):
    assert image.shape == (5, 65, 65)
    response = responses(image, spacing)
    mapped = maps(image, spacing)
    near_maps = [plane[NEAR] for plane in mapped]
    outer_maps = [plane[OUTER] for plane in mapped]
    proposals = (np.average(response, axis=0, weights=[1, 2, 4, 2, 1]),
                 .5*response[2]+.25*(response[1]+response[3]))
    for reader, count, proposal in zip(READERS, DIMS, proposals, strict=True):
        pair = localize(proposal, spacing)
        if pair is None:
            yield np.full((2, 2), -1), np.zeros(count)
            continue
        xy, score = pair
        central, neighbor, change = features(near_maps, *xy, spacing)
        vector = np.r_[central, neighbor, change, track(near_maps[0], xy, spacing), score]
        if reader == 'volume':
            _, outer, outer_change = features(outer_maps, *xy, spacing)
            vector = np.r_[vector, outer, outer_change, track(outer_maps[0], xy, spacing)]
        assert vector.shape == (count,) and np.isfinite(vector).all()
        yield xy, vector

def collect(seed, mode):
    dest = output_path(seed, mode)
    if dest.is_file():
        return
    with np.load(BASE/'data/input.npz') as bundle:
        sites = bundle['site']
        spacing = np.c_[bundle['sx'],bundle['sy']]
        if mode == 'raw':
            image = bundle['vols'][:, :, 1:-1]
    if mode == 'template':
        with np.load(BASE/'data/reference.npz') as bundle:
            image = bundle['signal'][:, :, 1:-1]
    if mode not in ('raw','template'):
        image = np.load(BASE/'render'/seed/(mode+'.npy'), mmap_mode='r')
    assert image.shape == (240,3,5,65,65)
    coords = np.empty((len(sites), 3, 2, 2, 2), np.int16)
    matrices = [np.empty((len(sites), 3, d), dtype=np.float64) for d in DIMS]
    for row in range(len(sites)):
        for condition in range(3):
            for j, (xy, vector) in enumerate(analyze(image[row,condition], spacing[row])):
                coords[row,condition,j] = xy
                matrices[j][row,condition] = vector
    tmp = dest.with_suffix('.partial.npz')
    np.savez_compressed(tmp, coords=coords, sites=sites,
                        **dict(zip(READERS,matrices,strict=True)))
    os.replace(tmp,dest)
    print('完成特征', seed, mode, flush=True)

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('seed')
    p.add_argument('mode')
    args = p.parse_args()
    collect(args.seed,args.mode)

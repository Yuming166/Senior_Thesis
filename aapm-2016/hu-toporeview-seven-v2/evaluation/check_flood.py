"""Compare the scalar-HU bottleneck routine to independent thresholded 26-connected components."""
from pathlib import Path
import ctypes
import subprocess
import tempfile
import json
import numpy as np
from scipy import ndimage

p=Path(__file__).resolve().parent
source=p.parent/'blind/flood.cpp'
rng=np.random.default_rng(20261121)
structure=np.ones((3,3,3),np.uint8)
with tempfile.TemporaryDirectory() as w:
    so=Path(w)/'kernel.so'
    subprocess.run(['g++','-O2','-std=c++17','-shared','-fPIC',str(source),'-o',str(so)],check=True)
    dll=ctypes.CDLL(str(so)); f=dll.widest
    arr=np.ctypeslib.ndpointer(dtype=np.float32,flags='C_CONTIGUOUS')
    f.argtypes=[arr,ctypes.c_int,ctypes.c_int,ctypes.c_int,ctypes.c_int,arr]
    tests=0
    for trial in range(15):
        a=rng.integers(-8,10,size=(7,12,13),dtype=np.int16).astype(np.float32)
        a[rng.random(a.shape)<.19]=-np.inf
        start=tuple(rng.integers(a.shape));a[start]=4.
        scores=np.zeros_like(a)
        f(a,*a.shape,np.ravel_multi_index(start,a.shape),scores)
        for t in range(-8,10):
            labeled,n=ndimage.label(a>=t,structure)
            expected=(labeled==labeled[start]) if labeled[start] else np.zeros_like(a,bool)
            assert np.array_equal(scores>=t,expected)
            tests+=1
    (p/'三维连通数值核验.json').write_text(json.dumps({'integer_threshold_comparisons':tests,'independent_reference':'scipy.ndimage.label, 26-neighbour, two signs and excluded voxels','threshold_connected_sets_match':True},indent=2))
    print(tests)

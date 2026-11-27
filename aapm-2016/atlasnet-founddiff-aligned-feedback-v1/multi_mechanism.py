"""Split the previous response correction into a known local support and its complement."""
import argparse

import nibabel as nib
import numpy as np

from multi_common import EXP, protocol
from shared_common import THRESHOLD, read, sha, write_rows
from shared_jobs import classify
from shared_joint import write_ct
from shared_score import describe, freeze, refs, source


def run(gpu):
    protocol()
    case, lesion = "L160", "L160_3"
    fd, _ = source(case, "founddiff", "validation")
    edited, _ = source(case, "response_300", "validation")
    for path in (fd, edited):
        assert sha(path) == read(path.resolve().with_suffix(".json"))["sha256"]
    base, corrected = (nib.load(p) for p in (fd, edited))
    assert np.array_equal(base.affine, corrected.affine) and base.shape == corrected.shape
    rows, _ = refs(case, base)
    annotation = next(q for q in rows if q["lesion"] == lesion)
    x, y, z = (int(round(float(annotation[k]))) for k in ("native_x", "native_y", "native_z"))
    hx, hy = (round(16/annotation[k]) for k in ("sx", "sy"))
    box = (slice(x-hx,x+hx), slice(y-hy,y+hy), slice(z-1,z+2))
    names = ("multi_mech_local", "multi_mech_outer")
    b = base.get_fdata(dtype=np.float32)
    c = corrected.get_fdata(dtype=np.float32)
    for name, other, picked in zip(names, (b,c), (c,b)):
        result = other.copy()
        result[box] = picked[box]
        write_ct(name, case, result, base, dict(development_known_location=True, lesion=lesion,
            source_blinded_arm="response_300", interpretation="local/complement split; not blind",
            support_xyz=[[s.start,s.stop] for s in box]))
    classify([(case,name) for name in names],gpu)
    detail = []
    for a in ("founddiff","response_300",*names):
        p = freeze(case,a,"validation")
        whole, local, _ = describe(case,a,"validation",p)
        row = next(q for q in local if q["lesion"] == lesion)
        detail.append(dict(**row, fixed_threshold=THRESHOLD, unmatched_top5=whole["top5_unmatched"],
                           unmatched_top50=whole["top50_unmatched"], all_top5_hits=whole["top5_hit_ids"]))
    write_rows(EXP/"results/L160_3局部与外围干预.csv",detail)


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("gpu",type=int)
    run(p.parse_args().gpu)

"""Fixed native-CT assessment for a supplied point; the model never moves that point."""
import numpy as np
from scipy import ndimage


def _vessel_at_focus(vessel, radius, core):
    """Trace a vessel across slices inside a 6-mm column through the supplied point."""
    labels, _ = ndimage.label(vessel & (radius <= 6)[:, :, None],
                              structure=np.ones((3, 3, 3), dtype=bool))
    span = 0
    burden = 0.0
    for component in np.unique(labels[:, :, 2][core]):
        if component == 0:
            continue
        part = labels == component
        length = int(np.count_nonzero(part.any(axis=(0, 1))))
        span = max(span, length)
        if length >= 3:
            burden = max(burden, float(np.mean(part[core])))
    return span, burden


def assess(ct, liver, vessels, xyz, spacing):
    """Compute persistent hypo/hyperattenuation, sector support and local vessel continuity."""
    x, y, zf = xyz
    z = int(round(zf))
    sx, sy = spacing[:2]
    x0 = max(0, int(np.floor(x-10/sx)))
    y0 = max(0, int(np.floor(y-10/sy)))
    x1 = min(ct.shape[0], int(np.ceil(x+10/sx))+1)
    y1 = min(ct.shape[1], int(np.ceil(y+10/sy))+1)
    if z < 2 or z+2 >= ct.shape[2]:
        raise ValueError("Five native slices are required for this protocol")
    crop = np.s_[x0:x1, y0:y1, z-2:z+3]
    hu = np.asarray(ct[crop], dtype=float)
    organ = np.asarray(liver[crop], dtype=bool)
    vessel = np.asarray(vessels[crop], dtype=bool)
    dx = (np.arange(x0, x1)[:, None]-x)*sx
    dy = (np.arange(y0, y1)[None, :]-y)*sy
    radius = np.hypot(dx, dy)
    core = radius <= 3
    annulus = (radius >= 6) & (radius <= 10)
    quadrants = 2*(dx >= 0).astype(int) + (dy >= 0).astype(int)
    dark = np.zeros(5)
    bright = np.zeros(5)
    valid = 0
    for i in range(5):
        inside = core & organ[:, :, i]
        ring = annulus & organ[:, :, i] & ~vessel[:, :, i]
        if inside.sum() < core.sum()/2 or ring.sum() < 12:
            continue
        center_hu = np.median(hu[:, :, i][inside])
        ring_hu = hu[:, :, i][ring]
        noise = max(1.0, 1.4826*np.median(np.abs(ring_hu-np.median(ring_hu))))
        contrast = []
        for quadrant in range(4):
            part = ring & (quadrants == quadrant)
            if part.sum() >= 4:
                contrast.append((np.median(hu[:, :, i][part])-center_hu)/noise)
        if len(contrast) < 3:
            continue
        valid += 1
        ordered = sorted(contrast)
        dark[i] = max(0.0, ordered[-3])
        bright[i] = max(0.0, -ordered[2])
    def persistent(series):
        return float(max(min(series[start:start+3]) for start in range(3)))
    dark_score, bright_score = persistent(dark), persistent(bright)
    span, burden = _vessel_at_focus(vessel, radius, core)
    evidence = max(dark_score, bright_score)*(1-burden)
    return dict(ld_evidence=evidence, dark_support=dark_score, bright_support=bright_score,
                valid_slices=valid, vessel_span=span, vessel_core_fraction=burden)


def judgement(baseline_score, local):
    cutoff = 0.5 if baseline_score > 0.5 else 1.0
    combined = local['ld_evidence']/cutoff
    decision = 'supported' if combined >= 1.0 else ('indeterminate' if combined >= 0.5 else 'insufficient')
    return dict(combined_score=combined, decision=decision)

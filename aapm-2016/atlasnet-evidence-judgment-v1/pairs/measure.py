"""Scores an anonymous low-dose patch, in native xyz order with five slices."""
import numpy as np


def measure(hu, liver, atlas_probability, xy_spacing):
    if hu.shape != liver.shape or hu.shape != atlas_probability.shape:
        raise ValueError("The aligned image, mask and probability must have identical shapes")
    if hu.shape[2] != 5 or any(n % 2 == 0 for n in hu.shape[:2]):
        raise ValueError("The volume must have a central pixel and five consecutive layers")
    if not np.isfinite(hu).all() or not np.isfinite(atlas_probability).all():
        raise ValueError("Non-finite input")
    if np.min(atlas_probability) < 0 or np.max(atlas_probability) > 1:
        raise ValueError("Invalid AtlasNet probability")
    sx, sy = xy_spacing
    hx, hy = np.array(hu.shape[:2]) // 2
    if min(hx * sx, hy * sy) < 10:
        raise ValueError("Patch truncates the outer annulus")
    x, y = np.ogrid[-hx:hx+1, -hy:hy+1]
    radius = np.hypot(x * sx, y * sy)
    core = radius <= 3
    ring = (radius >= 6) & (radius <= 10)
    records = []
    peaks = []
    for i in range(5):
        inside = core & liver[:, :, i]
        around = ring & liver[:, :, i]
        core_values = hu[:, :, i][inside].astype('float64')
        ring_values = hu[:, :, i][around].astype('float64')
        if len(core_values) < 3 or len(ring_values) < 10:
            raise ValueError("Insufficient liver coverage for the prespecified measurement")
        a = float(np.median(core_values))
        b = float(np.median(ring_values))
        mad = float(np.median(abs(ring_values - b)))
        standardized = (b - a) / max(1., 1.4826 * mad)
        peaks.append(float(atlas_probability[:, :, i][inside].max()))
        records.append(dict(offset=i-2, core_count=int(inside.sum()), ring_count=int(around.sum()),
                            core_median_hu=a, ring_median_hu=b, ring_mad_hu=mad,
                            ring_minus_core_hu=b-a, signed_contrast_to_noise=standardized,
                            atlas_core_max=peaks[-1]))
    return dict(evidence=float(np.median([r['signed_contrast_to_noise'] for r in records])),
                atlas=max(peaks)), records

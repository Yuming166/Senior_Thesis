"""Show the native CT planes underlying the lesion-level validation changes."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
import nibabel as nib
import numpy as np
from scipy import ndimage

from shared_common import OUT, csv_rows, locate, read
from shared_score import refs, spatial


def matched_independent_component(case, image, lesion):
    folder = OUT/"runs"/"independent"/"response_300"/case
    if not (folder/"candidates.json").is_file():
        return None
    targets, _ = refs(case, image)
    candidates = read(folder/"candidates.json")["candidates"]
    assignments = spatial.assignments(candidates, targets, [case])
    identifier = next((i for i, match in assignments.items() if match == lesion), None)
    if identifier is None:
        return None
    component_number = int(identifier.rsplit("C", 1)[1])
    mask = np.asarray(nib.load(folder/"native_mask.nii.gz").dataobj) == 1
    components, _ = ndimage.label(mask, structure=np.ones((3,3,3), dtype=np.uint8))
    return components == component_number


def main():
    case = "L160"
    labels = [r for r in csv_rows(OUT/"results"/f"{case}_geometry.csv")
              if r["matched"] == "True" and r["diagnosis"] == "Cancer (metastasis)"]
    arms = ("fidelity_time", "response_300", "features_300")
    native = locate(case)
    sources = [(native/"low.nii", "Low dose"), (native/"founddiff.nii", "FoundDiff"),
               *((OUT/"inputs"/a/f"{case}.nii", name) for a, name in
                 zip(arms, ("Matched fidelity", "Direct response", "Feature matching"))),
               (native/"routine.nii", "Routine dose")]
    images = [nib.load(path) for path, _ in sources]
    assert all(im.shape == images[0].shape and np.allclose(im.affine, images[0].affine)
               for im in images)
    sx, sy, _ = images[0].header.get_zooms()[:3]
    width, level = 150, 55
    margin_mm = 19
    independent = matched_independent_component(case, images[-1], "L160_2")
    fig, panels = plt.subplots(3*len(labels), len(images), figsize=(9.7, 13.7))
    fig.subplots_adjust(left=.15, right=.98, top=.927, bottom=.072, wspace=.035, hspace=.075)
    for col, (_, name) in enumerate(sources):
        panels[0, col].set_title(name, fontsize=9, pad=8)
    for idx, r in enumerate(labels):
        x, y = float(r["native_x"]), float(r["native_y"])
        z = int(float(r["native_z"]))
        lo_x, hi_x = int(np.floor(x-margin_mm/sx)), int(np.ceil(x+margin_mm/sx))
        lo_y, hi_y = int(np.floor(y-margin_mm/sy)), int(np.ceil(y+margin_mm/sy))
        assert lo_x >= 0 and lo_y >= 0 and hi_x <= images[0].shape[0] and hi_y <= images[0].shape[1]
        extent = [(lo_x-x-.5)*sx, (hi_x-x-.5)*sx, (lo_y-y-.5)*sy, (hi_y-y-.5)*sy]
        rad = float(r["workbook_radius"])*min(sx, sy)
        for layer in (-1, 0, 1):
            row = idx*3+layer+1
            for col, im in enumerate(images):
                ax = panels[row, col]
                tile = np.asarray(im.dataobj[lo_x:hi_x,lo_y:hi_y,z+layer], dtype=np.float32)
                ax.imshow(tile.T, cmap="gray", origin="lower", vmin=level-width/2,
                          vmax=level+width/2, interpolation="nearest", extent=extent)
                if layer == 0:
                    ax.add_patch(Circle((0,0), rad, fill=False, color="#f4ca64", alpha=.92,
                                        linestyle="dashed", linewidth=.75))
                if independent is not None and r["lesion"] == "L160_2" and col == 3:
                    fragment = independent[lo_x:hi_x,lo_y:hi_y,z+layer]
                    if fragment.any():
                        ax.contour(fragment.T, levels=[.5], colors=["#49d1ff"], linewidths=.9,
                                   extent=extent, origin="lower")
                ax.set_axis_off()
            first = panels[row, 0]
            first.text(-.09, .5, f"{r['lesion']}\n" + (f"z {layer:+d}" if layer else "z 0"),
                       transform=first.transAxes, fontsize=8, va="center", ha="right")
    fig.suptitle("L160 | validation metastases on native CT slices", fontsize=16, x=.15, ha="left", y=.977)
    fig.text(.15, .044, "Fixed W/L 150/55 HU. Dashed circles show the reference location on the annotated plane only.",
             fontsize=9)
    fig.text(.15, .030, "AtlasNet found L160_1 in the top 5, missed L160_2 and lost L160_3 across the adaptations.",
             fontsize=9)
    if independent is not None:
        fig.text(.15, .016, "The cyan outline shows the independent CLIP-Driven Universal match for L160_2.",
                 fontsize=9)
    fig.savefig(OUT/"results"/"L160逐灶原生切片.png", dpi=180)


if __name__ == "__main__":
    main()

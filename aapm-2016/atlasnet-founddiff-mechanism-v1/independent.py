"""Independent frozen Universal Model readout on the two mechanism cases."""
from pathlib import Path
import sys
import nibabel as nib
import numpy as np
from scipy import ndimage as nd

from prepare import ROOT, BASE, STUDY, GPT, SLABS, digest, dump, read, table
from common import save
from score import spatial

OUT = ROOT / "independent"
SOURCE = BASE / "detectors-v1"
TARGETS = {"L291_3", "L506_2"}


def execute():
    original_code = SOURCE / "code/infer_universal.py"
    code = original_code.read_text()
    needle = "dst=root/'runs/clip_universal'/(src.stem+'.nii.gz')"
    assert code.count(needle) == 1
    code = code.replace(needle, "dst=destination")
    model = {"__file__": str(original_code), "__name__": "frozen_universal"}
    exec(compile(code, str(original_code), "exec"), model)
    model["torch"].set_num_threads(4)
    net = model["load_model"]()
    volumes = {}
    anchors = read(GPT / "admin/anchors.json")
    for alias, entry in anchors.items():
        case, target = entry["case"], entry["target"]
        if target not in TARGETS:
            continue
        src = {
            "raw": SOURCE / "ct" / (case + ".nii"),
            "founddiff": STUDY / "runs" / alias / "reconstruction/founddiff/ct" / (case + ".nii"),
            "routine_slab": SLABS / "runs" / target / "reconstruction/routine_four/ct" / (case + ".nii"),
        }
        volumes[alias] = {}
        for arm, path in src.items():
            dest = OUT / alias / arm / (case + ".nii.gz")
            if arm == "raw":
                dest = SOURCE / "runs/clip_universal" / (case + ".nii.gz")
            else:
                dest.parent.mkdir(exist_ok=True, parents=True)
                model["destination"] = dest
                if not dest.exists():
                    print(alias, arm, "independent inference", flush=True)
                    model["run"](net, path)
            native, mask = nib.load(path), nib.load(dest)
            assert native.shape == mask.shape and np.allclose(native.affine, mask.affine, atol=1e-4)
            volumes[alias][arm] = dict(case=case, target=target, image=str(path), mask=str(dest),
                                      source_sha256=digest(path), mask_sha256=digest(dest))
    dump(OUT / "native_masks_frozen.json", {"volumes": volumes, "runner_sha256": digest(original_code),
         "weights_sha256": digest(SOURCE / "weights/clip_driven_universal_swin_unetr.pth")})


def components(mask, case, instance_geometry, spacing):
    label, _ = nd.label(mask, structure=np.ones((3,3,3), np.uint8))
    rows = []
    for idx, box in enumerate(nd.find_objects(label), 1):
        block = label[box] == idx
        areas = block.sum(axis=(0,1))
        best = np.flatnonzero(areas == areas.max())
        layer = int(best[(len(best) - 1) // 2])
        xx, yy = np.nonzero(block[:, :, layer])
        z = box[2].start + layer
        rows.append(dict(case=case, alias=case, candidate=f"{case}-{idx}",
                         x=float(xx.mean()+box[0].start), y=float(yy.mean()+box[1].start),
                         z_mm=instance_geometry["z_mm"][z],
                         volume_mm3=float(block.sum() * np.prod(spacing))))
    return rows


def score():
    lock = read(OUT / "native_masks_frozen.json")
    saved = {}
    for alias, arms in lock["volumes"].items():
        saved[alias] = {}
        for arm, row in arms.items():
            path = Path(row["mask"])
            assert digest(path) == row["mask_sha256"]
            mask = nib.load(path)
            geom = read(SOURCE / "ct" / (row["case"]+".json"))
            data = np.asanyarray(mask.dataobj) == 1
            saved[alias][arm] = components(data, row["case"], geom, mask.header.get_zooms())
    dump(OUT / "candidates_frozen.json", saved)
    refs = table(BASE / "blind-astra-v1/results/reference.csv")
    rows = []
    for alias, arms in saved.items():
        for arm, candidates in arms.items():
            row = lock["volumes"][alias][arm]
            case, target = row["case"], row["target"]
            reference = [dict(r, alias=case) for r in refs if r["case"] == case]
            matched = spatial.assignments(candidates, reference, [case])
            target_ref = next(x for x in reference if x["lesion"] == target)
            geo = read(SOURCE / "ct" / (case+".json"))
            z = int(np.argmin(np.abs(np.asarray(geo["z_mm"])-float(target_ref["z_mm"]))))
            x,y = [int(round(float(target_ref[k]))) for k in ("x","y")]
            mask = nib.load(row["mask"])
            covered = int(mask.dataobj[x,y,z] != 0)
            rows.append(dict(target=target, arm=arm, hit=int(target in matched.values()),
                             center_covered=covered, candidate_count=len(candidates), 
                             hits="|".join(sorted(matched.values())), unmatched=len(candidates)-len(matched)))
    save(ROOT / "results/独立冻结模型读出.csv", rows)
    for row in rows:
        print(row, flush=True)


if __name__ == "__main__":
    if not (OUT / "native_masks_frozen.json").exists():
        execute()
    score()

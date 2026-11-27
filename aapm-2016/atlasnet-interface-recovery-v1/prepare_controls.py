"""Make two exact-size synthetic output files for testing the legacy interface."""
from importlib.util import spec_from_file_location, module_from_spec
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from shutil import copyfile

import nibabel as nib
import numpy as np
from PIL import Image

from common import BASE,GPT,LEGACY,SLABS,RUNS,ROOT,ARMS,read,digest,dump


def engine():
    path=LEGACY/"reconstruction/reconstruct.py"
    lock=read(BASE/"astra-gptimage-contrast-v2/reconstruction/contrast_protocol.json")
    assert digest(path)==lock["old_reconstruction_code_sha256"]
    spec=spec_from_file_location("locked_writeback",path)
    frozen=module_from_spec(spec)
    spec.loader.exec_module(frozen)
    return frozen


def render_control(ref,meta,output,arm):
    canvas=Image.new("L",(1254,1254))
    for p in meta["panels"]:
        idx=p["index"]
        data=np.asarray(ref.dataobj[:,:,p["z_index"]],dtype=np.float32).T
        img=Image.fromarray(np.rint(np.clip((data+20.)/180.,0,1)*255).astype(np.uint8))
        canvas.paste(img.resize((627,627),Image.Resampling.LANCZOS),((idx%2)*627,(idx//2)*627))
    path=output/(arm+".png")
    part=output/(arm+".part")
    canvas.save(part,format="PNG")
    if path.exists():
        assert digest(path)==digest(part)
        part.unlink()
    else:
        part.replace(path)


def prep_job(item):
    alias,details=item
    case,target=details["case"],details["target"]
    trial=RUNS/alias
    (trial/"inputs").mkdir(parents=True,exist_ok=True)
    out=trial/"outputs"
    out.mkdir(exist_ok=True)
    manifest=GPT/"runs"/alias/"inputs/manifest.json"
    checks=read(GPT/"admin/generation_inputs_frozen.json")
    assert digest(manifest)==checks[f"runs/{alias}/inputs/manifest.json"]
    copyfile(manifest,trial/"inputs/manifest.json")
    meta=read(manifest)
    src=Path(meta["source_nifti"])
    assert digest(src)==meta["source_sha256"]
    ld=nib.load(src)
    reference=SLABS/"runs"/target/"reconstruction/routine_four/ct"/f"{case}.nii"
    ref_qc=read(reference.parent.parent/"qc.json")
    assert digest(reference)==ref_qc["output_sha256"]
    assert ref_qc["replaced_instances"]==[p["dicom_instance"] for p in meta["panels"]]
    routine=nib.load(reference)
    assert ld.shape==routine.shape and np.array_equal(ld.affine,routine.affine)
    for f in (GPT/"runs"/alias/"reconstruction").glob("*/qc.json"):
        assert read(f)["canvas_wh"]==[1254,1254]
    render_control(ld,meta,out,"low_raster")
    render_control(routine,meta,out,"routine_raster")
    frozen=engine()
    frozen.STUDY=trial
    frozen.HERE=trial/"reconstruction"
    frozen.ARMS=ARMS["interface"]
    for a in frozen.ARMS:
        q=frozen.process(a)
        print(alias,a,q["arm_pass"],[(p["moving_sample_dx_px"],p["moving_sample_dy_px"]) for p in q["panels"]],flush=True)
    return {"manifest":digest(trial/"inputs/manifest.json"),
            **{a:digest(out/(a+".png")) for a in frozen.ARMS}}


def main():
    anchors=read(GPT/"admin/anchors.json")
    assert len(anchors)==4
    with ThreadPoolExecutor(max_workers=4) as pool:
        receipts=dict(zip(anchors,pool.map(prep_job,anchors.items()),strict=True))
    dump(ROOT/"admin/controls_prepared.json",receipts)


if __name__=="__main__":
    main()

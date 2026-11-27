"""Domain-trained native-HU 2.5D conditional mean and DDIM with shared weights."""
from pathlib import Path
from importlib.util import spec_from_file_location, module_from_spec

import numpy as np
import nibabel as nib
import torch

from common import BASE,GPT,ROOT,RUNS,digest,dump,read

MODEL_DIR=BASE/"feedback-study-v2/model"
spec=spec_from_file_location("held_out_ct_diffusion",MODEL_DIR/"strong.py")
model=module_from_spec(spec)
spec.loader.exec_module(model)
torch.set_num_threads(4)
torch.set_num_interop_threads(1)


def save_volume(trial, arm, source, vol, edited, receipt):
    folder=trial/"reconstruction"/arm/"ct"
    folder.mkdir(parents=True,exist_ok=True)
    final=folder/(receipt["case"]+".nii")
    stage=final.with_name("writeback.nii")
    image=nib.Nifti1Image(vol,source.affine,source.header.copy())
    image.set_data_dtype(np.float32)
    for getter,setter in ((source.get_qform,image.set_qform),(source.get_sform,image.set_sform)):
        a,code=getter(coded=True)
        setter(a,int(code))
    nib.save(image,stage)
    verified=nib.load(stage)
    assert verified.shape==source.shape and np.array_equal(verified.affine,source.affine)
    original=np.asanyarray(source.dataobj)
    actual=np.asanyarray(verified.dataobj)
    changed=set(np.flatnonzero(np.any(actual!=original,axis=(0,1))).tolist())
    assert changed==set(edited)
    for z in edited:
        raw=original[:,:,z]
        same=(raw<=-20)|(raw>=160)
        assert np.array_equal(raw[same],actual[:,:,z][same])
    sha=digest(stage)
    if final.is_file():
        assert digest(final)==sha
        stage.unlink()
    else:
        stage.replace(final)
    record={**receipt,"arm_pass":True,"volume":str(final),"volume_sha256":sha,
            "normalization":"native HU, shared low-dose edge taper on model residual",
            "input_modalities":["original low-dose HU"],"plane_count_changed":len(changed)}
    dump(folder.parent/"qc.json",record)


@torch.inference_mode()
def main():
    aliases=read(GPT/"admin/anchors.json")
    bycase={}
    for alias in aliases:
        trial=RUNS/alias
        m=read(trial/"inputs/manifest.json")
        # The restoration model only receives the three indicated native low-dose planes.
        pid=m["case"]
        p=Path(m["source_nifti"])
        assert digest(p)==m["source_sha256"]
        if pid not in bycase:
            fold=1-model.CASES.index(pid)%2
            weights=MODEL_DIR/f"strong_fold{fold}.pt"
            artifact=torch.load(weights,map_location="cpu",weights_only=True)
            assert pid in artifact["held"] and pid not in artifact["train"]
            bycase[pid]=(model.load_for(pid,"cpu"),digest(weights),artifact["held"],artifact["train"])
        net,checkpoint,held,training=bycase[pid]
        source=nib.load(p)
        vol=np.asarray(source.dataobj,dtype=np.float32)
        outputs={key:vol.copy() for key in ("mean_hu","diff_hu")}
        native=[row["z_index"] for row in m["panels"]]
        inputs={}
        for z in native:
            order=[z-1,z,z+1]
            assert min(order)>=0 and max(order)<vol.shape[-1]
            q=torch.from_numpy(np.stack([vol[:,:,i] for i in order])[None]).contiguous(memory_format=torch.channels_last)
            means,_=net.cond(q)
            fixed=q[:,1:2]+50*means
            rng=np.random.default_rng(100000*int(pid[1:])+z)
            eps=torch.from_numpy(rng.standard_normal((1,1,*vol.shape[:2]),dtype=np.float32))
            sample=model.synth(net,q,eps)
            assert all(np.isfinite(v).all() for v in (fixed.numpy(),sample.numpy()))
            ld=vol[:,:,z]
            taper=np.clip(np.minimum(ld+20.,160.-ld)/5.,0.,1.)
            for arm,v in (("mean_hu",fixed),("diff_hu",sample)):
                outputs[arm][:,:,z]=ld+taper*(v[0,0].numpy()-ld)
            inputs[z]=order
        stats=dict(case=pid,checkpoint_sha256=checkpoint,training_cases=training,held_out_cases=held,
                  source_sha256=m["source_sha256"],native_output_slices=native,native_input_slices=inputs,
                  model_code_sha256=digest(MODEL_DIR/"strong.py"),execution="CPU float32")
        for arm,vol_out in outputs.items():
            save_volume(trial,arm,source,vol_out,native,stats)
        print(alias,pid,"both model conditions prepared",flush=True)
    dump(ROOT/"admin/recoveries_prepared.json",{"aliases":list(aliases),"statuses":"all matched masks and CT provenance checked"})


if __name__=="__main__":
    main()

"""Whole-volume CLIP-Driven Universal Model readout, independent of AtlasNet training."""
import argparse
import sys
import nibabel as nib
import numpy as np

from study import BASE, ROOT, MECHANISM, LD, RD, HELD_CASES, CHALLENGE, arm_volume, digest, dump, local_module, read


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("case",choices=HELD_CASES)
    parser.add_argument("--include-legacy",action="store_true")
    args=parser.parse_args()
    case=args.case
    source=BASE/"detectors-v1"
    train_code=source/"code/infer_universal.py"
    original=train_code.read_text()
    old="dst=root/'runs/clip_universal'/(src.stem+'.nii.gz')"
    assert original.count(old)==1
    env={"__file__":str(train_code),"__name__":"frozen_universal"}
    exec(compile(original.replace(old,"dst=destination"),str(train_code),"exec"),env)
    env["torch"].set_num_threads(4)
    net=env["load_model"]()
    sys.path.insert(0,str(MECHANISM))
    try:
        components=local_module("legacy_components",MECHANISM/"independent.py").components
    finally:
        sys.path.pop(0)
    base=ROOT/"runs"/case/"independent"
    base.mkdir(exist_ok=True,parents=True)
    result={}
    arms=["raw","founddiff","fidelity","detection_sft"]
    if not CHALLENGE:
        arms.append("routine")
    if args.include_legacy:
        arms.insert(2,"legacy")
    for arm in arms:
        if arm=="raw" and not CHALLENGE:
            src=LD/(case+".nii")
            dst=source/"runs/clip_universal"/(case+".nii.gz")
        elif arm=="routine":
            src=RD/(case+".nii")
            dst=BASE/"detectors-full-v1/runs/clip_universal"/(case+".nii.gz")
        else:
            src=LD/(case+".nii") if arm=="raw" else arm_volume(case,arm)
            expected=read(src.with_suffix(".json"))
            assert digest(src)==expected["sha256"]
            dst=base/(arm+f"-{case}.nii.gz")
            env["destination"]=dst
            if not dst.exists():
                print(case,arm,"running independent reader",flush=True)
                env["run"](net,src)
        original_ct=nib.load(src)
        mask=nib.load(dst)
        assert original_ct.shape==mask.shape and np.allclose(original_ct.affine,mask.affine,atol=1e-4)
        m=np.asanyarray(mask.dataobj)==1
        geo=read(LD/(case+".json"))
        points=components(m,case,geo,original_ct.header.get_zooms())
        result[arm]={"candidates":points,"input_sha256":digest(src),"mask_sha256":digest(dst)}
        print(case,arm,len(points),"candidates",flush=True)
    dump(base/"candidates_frozen.json",result)
    print(case,"complete",flush=True)


if __name__=="__main__":
    main()

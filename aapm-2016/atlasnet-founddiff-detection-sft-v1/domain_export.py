"""Adapt FoundDiff's already-assembled whole-volume lesion-logit field."""
import argparse
import shutil
from pathlib import Path

import numpy as np
import torch
from study import ROOT, ORIGINAL, HELD_CASES, TRAIN_CASES, digest, dump, read, arm_volume
from observer import DomainHead, REGION


@torch.inference_mode()
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("case",choices=HELD_CASES)
    case=parser.parse_args().case
    torch.set_num_threads(5)
    base=ROOT/"runs"/case/"atlas"/"founddiff"/".stages"/(case+".logits")
    records=ROOT/"runs"/case/"atlas"/"domain_adapter"
    final=records/".stages"/(case+".logits")
    if (records/case/"complete.json").exists() or final.exists():
        return
    path=ROOT/"admin/domain_adapter.pt"
    assert digest(path)==read(ROOT/"admin/training_complete.json")["checkpoints"]["domain_adapter"]
    weights=torch.load(path,map_location="cpu",weights_only=True)
    assert case not in weights["train"] and tuple(weights["train"])==TRAIN_CASES
    head=DomainHead().eval()
    head.load_state_dict(weights["state"],strict=True)
    ledger=read(base/"metadata.json")
    source_ct=arm_volume(case,"founddiff")
    assert ledger["source_sha256"]==digest(source_ct)
    work=final.with_name(final.name+".part")
    work.mkdir(parents=True,exist_ok=True)
    details=base/"logits.npy"
    originals=np.load(details,mmap_mode="r",allow_pickle=False)
    assert originals.shape[0]==18
    out=np.lib.format.open_memmap(work/"logits.npy",mode="w+",dtype=originals.dtype,shape=originals.shape)
    diff=0.0
    for i in range(0,originals.shape[1],8):
        j=i+8
        block=np.array(originals[:,i:j])
        inp=torch.from_numpy(np.ascontiguousarray(np.moveaxis(block,0,-1)))
        output=head(inp).numpy()
        diff=max(diff,float(np.abs(output-block[REGION]).max()))
        block[REGION]=output
        out[:,i:j]=block
    out.flush()
    del out
    shutil.copyfile(base/"props.pkl",work/"props.pkl")
    ledger.update({"detector_domain_head_sha256":digest(path),"changed_logit_channel":REGION,
                   "detector_domain_pass":"learned residual on the assembled frozen AtlasNet logits",
                   "max_logit_delta":diff})
    dump(work/"metadata.json",ledger)
    work.replace(final)
    print(case,"domain logits staged; same FoundDiff image",flush=True)


if __name__=="__main__":
    main()

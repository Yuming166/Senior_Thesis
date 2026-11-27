"""Apply both adapters with the same full-liver, coordinate-free overlap rule."""
import argparse
import sys

import nibabel as nib
import numpy as np
from scipy import ndimage
import torch

from study import ROOT, LD, LIVER, MECHANISM, HELD_CASES, TRAIN_CASES, arm_volume, digest, dump, read
from restore_volumes import save_native
sys.path.insert(0,str(MECHANISM/"training"))
from train import Correction, BORDER

WRITE_WEIGHTS=(0.25,1.0,0.25)


def starts_for(axis,side,middle):
    last=axis-side
    return sorted(set([*range(0,last+1,max(middle//2,1)),last]))


def batched_pass(raw, fd, liver, model, side, device):
    sx,sy,nz=raw.shape
    inner=side-2*BORDER
    positions=[(x,y) for x in starts_for(sx,side,inner) for y in starts_for(sy,side,inner)]
    window=np.arange(inner,dtype=np.float32)
    edge=(np.minimum(window+1,inner-window)/4).clip(0,1)
    window2=edge[:,None]*edge[None,:]
    corrected=fd.copy()
    # Track only the current and next native planes to keep memory bounded.
    rolling={}
    modified=0
    total_targets=0
    for center_z in range(2,nz-2):
        outputs=range(center_z-1,center_z+2)
        possible=np.any(liver[:,:,center_z-1:center_z+2],axis=-1)
        step_mask=ndimage.binary_dilation(possible,iterations=4) if possible.any() else possible
        tiles=[(x,y) for x,y in positions
               if np.any(step_mask[x+BORDER:x+side-BORDER,y+BORDER:y+side-BORDER])]
        depth=slice(center_z-2,center_z+3)
        for offset in range(0,len(tiles),24):
            chunk=tiles[offset:offset+24]
            inputs=[]
            for vol in (raw,fd):
                all_patches=np.stack([np.moveaxis(vol[x:x+side,y:y+side,depth],-1,0) for x,y in chunk])
                inputs.append(torch.from_numpy(all_patches).to(device))
            result=model(*inputs).cpu().numpy()
            for tile,(x,y) in zip(result,chunk,strict=True):
                take=(slice(x+BORDER,x+side-BORDER),slice(y+BORDER,y+side-BORDER))
                tile=tile[:,BORDER:-BORDER,BORDER:-BORDER]
                for plane,z,weight in zip(tile,outputs,WRITE_WEIGHTS,strict=True):
                    if z not in rolling:
                        rolling[z]=(np.zeros((sx,sy),np.float32),np.zeros((sx,sy),np.float32))
                    accum,count=rolling[z]
                    taper=window2*weight
                    accum[take] += (plane - fd[:,:,z][take])*taper
                    count[take] += taper
        commit=[center_z-1] if center_z<nz-3 else list(outputs)
        for k in commit:
            mask=liver[:,:,k]
            if not mask.any():
                rolling.pop(k,None)
                continue
            assert k in rolling, f"Missing liver slice {k}"
            sums,counts=rolling.pop(k)
            assert np.all(counts[mask]>0)
            halo=ndimage.binary_dilation(mask,iterations=4)
            support=halo&(counts>0)
            outside=ndimage.distance_transform_edt(~mask)
            strength=np.clip(1-outside/5,0,1)
            plane=corrected[:,:,k]
            plane[support] += sums[support]/counts[support]*strength[support]
            modified += int(np.count_nonzero(plane!=fd[:,:,k]))
            total_targets+=int(mask.sum())
    assert not rolling
    assert total_targets==int(liver[:,:,1:-1].sum())
    assert np.array_equal(corrected[:,:,[0,-1]],fd[:,:,[0,-1]])
    return corrected, modified, total_targets


@torch.inference_mode()
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("case",choices=HELD_CASES)
    parser.add_argument("--legacy",action="store_true")
    args=parser.parse_args()
    c=args.case
    torch.set_num_threads(4)
    device=torch.device("cuda")
    raw_path=LD/(c+".nii")
    base_path=arm_volume(c,"founddiff")
    base_qc=read(base_path.with_suffix(".json"))
    assert digest(base_path)==base_qc["sha256"] and digest(raw_path)==base_qc["ld_sha256"]
    img=nib.load(raw_path)
    fd_img=nib.load(base_path)
    mask_path=LIVER/(c+".nii.gz")
    liver_img=nib.load(mask_path)
    assert img.shape==fd_img.shape==liver_img.shape and np.array_equal(img.affine,fd_img.affine)
    assert np.allclose(img.affine,liver_img.affine,atol=1e-4,rtol=0)
    raw=img.get_fdata(dtype=np.float32)
    founddiff=fd_img.get_fdata(dtype=np.float32)
    liver=np.asanyarray(liver_img.dataobj)>0
    sp=img.header.get_zooms()
    side=2*round(52/(sp[0]+sp[1]))
    arms=("legacy",) if args.legacy else ("fidelity","detection_sft")
    for name in arms:
        path=ROOT/"admin"/f"{name}.pt"
        sha=read(ROOT/"admin/legacy_complete.json")["sha256"] if args.legacy else read(ROOT/"admin/training_complete.json")["checkpoints"][name]
        assert digest(path)==sha
        state=torch.load(path,map_location="cpu",weights_only=True)
        assert c not in state["train"] and tuple(state["train"])==TRAIN_CASES
        model=Correction().to(device).eval()
        model.load_state_dict(state["state"],strict=True)
        result,modified,covered=batched_pass(raw,founddiff,liver,model,side,device)
        dst=arm_volume(c,name)
        save_native(result,img,dst)
        dump(dst.with_suffix(".json"),dict(case=c,arm=name,sha256=digest(dst),
             source_founddiff=base_qc["sha256"],source_low_dose=base_qc["ld_sha256"],
             liver_mask_sha256=digest(mask_path),weights_sha256=sha,
             modified_voxels=modified,liver_voxels_covered=covered,
             liver_voxels_at_scan_end=int(liver[:,:,[0,-1]].sum()),tiling_no_lesion_annotations=True))
        print(c,name,modified,covered,flush=True)


if __name__=="__main__":
    main()

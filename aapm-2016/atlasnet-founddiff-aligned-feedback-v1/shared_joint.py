"""Write both non-overlapping routine inserts into one unchanged FoundDiff background."""
import nibabel as nib
import numpy as np
from pathlib import Path
from shared_common import OUT, TCIA, read, protocol, save, sha


def write_ct(arm,case,value,origin,metadata):
    folder=OUT/"inputs"/arm
    folder.mkdir(parents=True,exist_ok=True)
    dst=folder/(case+".nii")
    hdr=origin.header.copy()
    hdr.set_data_dtype(np.float32)
    small=dst.with_suffix(".partial.nii")
    nib.save(nib.Nifti1Image(value,origin.affine,hdr),small)
    small.replace(dst)
    assert np.array_equal(nib.load(dst).affine,origin.affine)
    save(dst.with_suffix(".json"),dict(sha256=sha(dst),case=case,arm=arm,**metadata))


def main():
    protocol()
    cards=read(TCIA/"admin/真实转移灶恢复训练样本.json")
    origin=nib.load(cards[0]["background"])
    base=origin.get_fdata(dtype=np.float32)
    joint=base.copy()
    edited=np.zeros_like(base,dtype=bool)
    for card in cards:
        src=Path(card["scoped_teacher"])
        assert sha(src)==card["hashes"][src.name]
        img=nib.load(src)
        assert img.shape==origin.shape and np.array_equal(img.affine,origin.affine)
        box=tuple(slice(a,b) for a,b in card["support_xyz"])
        assert not edited[box].any()
        joint[box]=np.asanyarray(img.dataobj[box])
        edited[box]=True
    assert np.array_equal(joint[~edited],base[~edited])
    write_ct("joint",cards[0]["case"],joint,origin,
             dict(outside_scope_equal=True,sites=[c["lesion"] for c in cards],
                  changed_voxels=int(np.count_nonzero(joint!=base))))


if __name__=="__main__":
    main()

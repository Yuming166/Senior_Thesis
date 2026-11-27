from pathlib import Path
import nibabel as nib, numpy as np
d=Path(__file__).resolve().parents[1]
for p in sorted((d.parent/'detectors-v1/ct').glob('*.nii')):
    img=nib.load(p); a=np.asarray(img.dataobj)
    b=np.empty_like(a)
    for k in range(a.shape[-1]):
        acc=a[:,:,max(0,k-1)].astype(np.int32)+2*a[:,:,k].astype(np.int32)+a[:,:,min(a.shape[-1]-1,k+1)]
        b[:,:,k]=np.rint(acc*.25).astype(a.dtype)
    nib.save(nib.Nifti1Image(b,img.affine,img.header.copy()),d/'ct'/p.name)
    meta=d/'ct'/p.with_suffix('.json').name
    if not meta.exists(): meta.symlink_to(p.with_suffix('.json'))
    print(p.stem,flush=True)

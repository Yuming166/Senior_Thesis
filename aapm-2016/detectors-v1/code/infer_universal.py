"""ICCV 2023 CLIP-Driven Universal Model. Apply its liver and liver-tumor heads."""
import os
import sys
from pathlib import Path
root = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(root/'code/universal_deps'), str(root/'code/universal_source')]
os.environ['OMP_NUM_THREADS']='4'
import nibabel as nib
import numpy as np
import torch
from nibabel.processing import resample_from_to
from scipy import ndimage as nd
from monai.inferers import sliding_window_inference
from model.Universal_model import Universal_model

def load_model():
    net = Universal_model((96,96,96),1,32,backbone='swinunetr',encoding='word_embedding')
    state = torch.load(root/'weights/clip_driven_universal_swin_unetr.pth',map_location='cpu',weights_only=True)['net']
    params = {}
    for k,v in state.items():
        name = k.removeprefix('module.')
        if any(p in k for p in ('swinViT','encoder','decoder')) and not name.startswith('backbone.'):
            name='backbone.'+name
        params[name]=v
    missing, unexpected=net.load_state_dict(params,strict=False)
    print('checkpoint',len(params),'missing',missing,'unexpected',unexpected,flush=True)
    assert not unexpected and not missing
    # The dynamic heads process each class independently. Keep published classes 6 and 27.
    net.organ_embedding=net.organ_embedding[[5,26]]
    net.class_num=2
    return net.eval().cuda()

def run(net,src):
    dst=root/'runs/clip_universal'/(src.stem+'.nii.gz')
    original=nib.load(src)
    img=nib.as_closest_canonical(original)
    zoom=nib.affines.voxel_sizes(img.affine)
    grid=img.affine.copy()
    grid[:3,:3] *= 1.5/zoom
    shape=tuple(np.rint((np.array(img.shape)-1)*zoom/1.5+1).astype(int))
    # Match the authors' RAS orientation, 1.5 mm grid, border padding, HU window and foreground crop.
    raw=nib.Nifti1Image(img.get_fdata(dtype=np.float32),img.affine)
    x=resample_from_to(raw,(shape,grid),order=1,mode='nearest').get_fdata(dtype=np.float32)
    np.clip((x+175)/425,0,1,out=x)
    box=nd.find_objects((x>0).astype(np.uint8))[0]
    data=torch.from_numpy(np.ascontiguousarray(x[box]))[None,None]
    with torch.inference_mode():
        scores=sliding_window_inference(data,(96,96,96),1,net,overlap=0.5,mode='gaussian',sw_device='cuda',device='cpu')
    liver,tumor=(scores[0]>0).numpy()
    labs,n=nd.label(liver,np.ones((3,3,3)))
    if n:
        size=np.bincount(labs.ravel());size[0]=0
        liver=labs==size.argmax()
    structure=np.ones((5,5,5),bool)
    roi=nd.binary_dilation(nd.binary_closing(liver,structure),structure)
    mask=np.zeros(shape,np.uint8)
    mask[box]=tumor & roi
    native=resample_from_to(nib.Nifti1Image(mask,grid),original,order=0)
    tmp=dst.with_name(src.stem+'.partial.nii.gz')
    nib.save(native,tmp);tmp.replace(dst)

if __name__=='__main__':
    torch.set_num_threads(4)
    model=load_model()
    for src in sorted((root/'ct').glob('*.nii')):
        if len(sys.argv)>1 and src.stem not in sys.argv[1:]:continue
        if (root/'runs/clip_universal'/(src.stem+'.nii.gz')).exists():continue
        print('start',src.stem,flush=True)
        run(model,src)
        print('finished',src.stem,flush=True)

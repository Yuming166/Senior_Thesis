"""Differentiable AtlasNet readout on a physical ROI of a locally modified CT."""
from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations, product

import numpy as np
from nibabel.orientations import aff2axcodes
import torch
from scipy.ndimage import zoom
from skimage.transform import resize
from torch.utils.checkpoint import checkpoint

from nnunetv2.inference.sliding_window_prediction import compute_gaussian
from nnunetv2.preprocessing.resampling.default_resampling import determine_do_sep_z_and_axis

from official_roi import REGION


@lru_cache(maxsize=24)
def weights(n, m, order):
    if n == m:
        return np.eye(n,dtype=np.float32)
    rows=[]
    basis=np.zeros(n,dtype=np.float64)
    for i in range(n):
        basis[i]=1
        rows.append(resize(basis,(m,),order=order,mode="edge",clip=False,anti_aliasing=False))
        basis[i]=0
    return np.asarray(rows,dtype=np.float32).T.copy()


def apply_axes(tensor, matrices):
    for axis, matrix in enumerate(matrices):
        tensor=(tensor.movedim(axis,-1)@matrix.T).movedim(-1,axis)
    return tensor


def geometry(spacing_from,spacing_to):
    separate,axis=determine_do_sep_z_and_axis(None,spacing_from,spacing_to)
    if separate:
        assert axis==0,axis
    return separate


def unclipped_resize(data,shape,separate):
    if separate:
        tmp=np.stack([resize(plane,shape[1:],order=3,mode="edge",clip=False,anti_aliasing=False) for plane in data])
        return zoom(tmp,(shape[0]/data.shape[0],1,1),order=0,mode="nearest",grid_mode=True)
    return resize(data,shape,order=3,mode="edge",clip=False,anti_aliasing=False)


@dataclass
class Tile:
    slices: tuple
    start: tuple
    output: tuple
    indices: tuple
    gaussian: torch.Tensor
    input_matrices: tuple


class AlignedObserver:
    def __init__(self,predictor,ct_path,props,model_shape,edit_xyz,mask_xyz):
        self.pred=predictor
        self.device=predictor.device
        self.network=predictor.network.to(self.device).eval().requires_grad_(False)
        self.network.load_state_dict(predictor.list_of_parameters[0],strict=True)
        config=predictor.configuration_manager
        assert tuple(predictor.plans_manager.transpose_forward)==(0,1,2)
        assert config.normalization_schemes==["CTNormalization"] and config.use_mask_for_norm==[False]
        assert config.configuration["resampling_fn_data_kwargs"]=={"is_seg":False,"order":3,"order_z":0,"force_separate_z":None}
        assert config.configuration["resampling_fn_probabilities_kwargs"]=={"is_seg":False,"order":1,"order_z":0,"force_separate_z":None}
        raw,reader_props=predictor.plans_manager.image_reader_writer_class().read_images([str(ct_path)])
        assert reader_props["spacing"]==props["spacing"]
        assert aff2axcodes(reader_props["nibabel_stuff"]["original_affine"])==("L","P","S")
        assert tuple(raw.shape[1:])==tuple(props["shape_before_cropping"])
        self.model_shape=tuple(model_shape)
        self.crop=tuple(slice(a,b) for a,b in props["bbox_used_for_cropping"])
        assert all(n>=p for n,p in zip(self.model_shape,config.patch_size))
        self.spacing=np.asarray(props["spacing"])
        self.target_spacing=np.asarray(config.spacing)
        orig_shape=tuple(raw.shape[1:])
        ox,oy,oz=edit_xyz
        self.edit_box=(slice(oz.start,oz.stop),slice(orig_shape[1]-oy.stop,orig_shape[1]-oy.start),
                       slice(orig_shape[2]-ox.stop,orig_shape[2]-ox.start))
        self.edit_box=tuple(slice(e.start-c.start,e.stop-c.start) for e,c in zip(self.edit_box,self.crop))
        cropped=raw[(0,*self.crop)].copy()
        assert all(0<e.start<e.stop<n for e,n in zip(self.edit_box,cropped.shape))
        self.original_shape=cropped.shape
        self.intensity=predictor.plans_manager.foreground_intensity_properties_per_channel["0"]
        normalized=self.normalize(cropped)
        self.base_edit=self.tensor(normalized[self.edit_box].copy())
        self.separate_input=geometry(self.spacing,self.target_spacing)
        self.base=self.tensor(unclipped_resize(normalized.astype(np.float64),self.model_shape,self.separate_input).astype(np.float32))
        self.bounds(normalized)
        self.kernels=tuple(weights(n,m,0 if ax==0 and self.separate_input else 3)[:,e]
                           for ax,(n,m,e) in enumerate(zip(cropped.shape,self.model_shape,self.edit_box)))
        # All student modifications have the same bounded support. Tensor indexing is in ZYX/RAS.
        roi_native=np.array(np.nonzero(mask_xyz.transpose(2,1,0)[:,::-1,::-1]),dtype=np.int64)
        self.native_indices=tuple(roi_native)
        roi=roi_native-np.asarray([c.start for c in self.crop])[:,None]
        assert all(0<=a.min() and a.max()<n for a,n in zip(roi,cropped.shape))
        roi_bounds=tuple(slice(a.min(),a.max()+1) for a in roi)
        self.roi_indices=tuple(self.tensor(a-b.start,torch.long) for a,b in zip(roi,roi_bounds))
        separate_export=geometry(self.target_spacing,self.spacing)
        output_axes=[weights(m,n,0 if ax==0 and separate_export else 1)[b]
                     for ax,(m,n,b) in enumerate(zip(self.model_shape,cropped.shape,roi_bounds))]
        self.out_roi=tuple(slice(lo[0],lo[-1]+1) for lo in [np.flatnonzero(np.any(a!=0,axis=0)) for a in output_axes])
        self.out_matrices=tuple(self.tensor(a[:,s]) for a,s in zip(output_axes,self.out_roi))
        self.roi_shape=tuple(s.stop-s.start for s in self.out_roi)
        g=compute_gaussian(tuple(config.patch_size),sigma_scale=1./8,value_scaling_factor=10,device=torch.device("cpu"))
        self.tiles=[]
        for sl in predictor._internal_get_sliding_window_slicers(self.model_shape):
            window=sl[1:]
            intersection=tuple(slice(max(a.start,b.start),min(a.stop,b.stop)) for a,b in zip(window,self.out_roi))
            if any(s.start>=s.stop for s in intersection):
                continue
            output=tuple(slice(p.start-o.start,p.stop-o.start) for p,o in zip(intersection,self.out_roi))
            indices=tuple(self.tensor(np.arange(p.start-w.start,p.stop-w.start),torch.long) for p,w in zip(intersection,window))
            mesh=tuple(torch.meshgrid(*indices,indexing="ij"))
            spatial=tuple(slice(p.start-w.start,p.stop-w.start) for p,w in zip(intersection,window))
            self.tiles.append(Tile(window,tuple(s.start for s in window),output,mesh,g[spatial].to(self.device),
                                   tuple(self.tensor(e[s].copy()) for e,s in zip(self.kernels,window))))
        assert self.tiles
        mirror=[i+2 for i in predictor.allowed_mirroring_axes]
        self.mirrors=[()]+[t for n in range(1,len(mirror)+1) for t in combinations(mirror,n)]

    def tensor(self,numpy,dtype=torch.float32):
        return torch.as_tensor(numpy,device=self.device,dtype=dtype)

    def normalize(self,data):
        p=self.intensity
        if isinstance(data,np.ndarray):
            data=np.clip(data,p["percentile_00_5"],p["percentile_99_5"])
        else:
            data=data.clamp(p["percentile_00_5"],p["percentile_99_5"])
        return (data-p["mean"])/p["std"]

    def bounds(self,normalized):
        z,y,x=self.edit_box
        if self.separate_input:
            slab=normalized[z]
            parts=[slab[:,:y.start],slab[:,y.stop:],slab[:,y,:x.start],slab[:,y,x.stop:]]
            self.outside_min=self.tensor(np.min([p.min(axis=(1,2)) for p in parts],axis=0))
            self.outside_max=self.tensor(np.max([p.max(axis=(1,2)) for p in parts],axis=0))
            self.norm_min=self.tensor(normalized.min(axis=(1,2)))
            self.norm_max=self.tensor(normalized.max(axis=(1,2)))
            self.source_planes=self.tensor(weights(normalized.shape[0],self.model_shape[0],0).argmax(axis=1),torch.long)
        else:
            parts=[normalized[:z.start],normalized[z.stop:],normalized[z,:y.start],normalized[z,y.stop:],
                   normalized[z,y,:x.start],normalized[z,y,x.stop:]]
            self.outside_min=self.tensor(min(p.min() for p in parts))
            self.outside_max=self.tensor(max(p.max() for p in parts))

    def replacement(self,edited_hu):
        edited_norm=self.normalize(edited_hu)
        if self.separate_input:
            low=self.norm_min.clone()
            high=self.norm_max.clone()
            low[self.edit_box[0]]=torch.minimum(self.outside_min,edited_norm.amin(dim=(1,2)))
            high[self.edit_box[0]]=torch.maximum(self.outside_max,edited_norm.amax(dim=(1,2)))
            low=low[self.source_planes]
            high=high[self.source_planes]
        else:
            low=torch.minimum(self.outside_min,edited_norm.min())
            high=torch.maximum(self.outside_max,edited_norm.max())
        return edited_norm-self.base_edit,low,high

    def soften(self,delta,low,high,slices,matrices):
        if self.separate_input:
            low=low[slices[0]][:,None,None]
            high=high[slices[0]][:,None,None]
        return (self.base[slices]+apply_axes(delta,matrices)).clamp(min=low,max=high)

    def forward(self,edited_hu):
        delta,low,high=self.replacement(edited_hu)
        preds=torch.zeros(self.roi_shape,dtype=torch.float16,device=self.device)
        normalizer=torch.zeros_like(preds)
        for tile in self.tiles:
            x=self.soften(delta,low,high,tile.slices,tile.input_matrices)[None,None].contiguous()
            total=None
            for dims in self.mirrors:
                def view(input_tile, axes=dims, indices=tile.indices):
                    with torch.autocast("cuda"):
                        p=self.network(torch.flip(input_tile,axes) if axes else input_tile)
                        if axes:
                            p=torch.flip(p,axes)
                        return p[0,REGION][indices]
                observed=checkpoint(view,x,use_reentrant=False) if x.requires_grad else view(x)
                total=observed if total is None else total+observed
            # nnU-Net's CPU accumulator writes back half precision in official tile order.
            v=total/len(self.mirrors)*tile.gaussian
            view=preds[tile.output].clone()+v
            preds[tile.output]=view
            normalizer[tile.output]+=tile.gaussian
        assert bool((normalizer>0).all())
        model_roi=preds/normalizer
        native_roi=apply_axes(model_roi.float(),self.out_matrices).half()
        return native_roi[self.roi_indices].float()

    def official_roi(self,mapped,bbox):
        assert np.array_equal(bbox,[(s.start,s.stop) for s in self.crop])
        offsets=tuple(i-s.start for i,s in zip(self.native_indices,self.crop))
        return mapped[offsets].astype(np.float32)


def pooled(out):
    k=min(max(8,out.numel()//6),64)
    return out.topk(k).values.mean()

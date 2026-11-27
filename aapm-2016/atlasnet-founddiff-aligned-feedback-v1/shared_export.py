"""Schedule the existing native probability resampler independently per output channel."""
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from nnunetv2.inference.export_prediction import convert_predicted_logits_to_segmentation_with_correct_shape as original


def resample_channels(resampler,logits,shape,source_spacing,target_spacing):
    output=np.empty((len(logits),*shape),dtype=np.asarray(logits[:1]).dtype)
    def write(channel):
        output[channel]=resampler(logits[channel:channel+1],shape,source_spacing,target_spacing)[0]
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(write,range(len(logits))))
    return output


class Configuration:
    def __init__(self,source):
        self.source=source

    def __getattr__(self,name):
        return getattr(self.source,name)

    def resampling_fn_probabilities(self,logits,shape,source_spacing,target_spacing):
        return resample_channels(self.source.resampling_fn_probabilities,logits,shape,source_spacing,target_spacing)


def convert(logits,plans,configuration,manager,properties,**kwargs):
    return original(logits,plans,Configuration(configuration),manager,properties,**kwargs)

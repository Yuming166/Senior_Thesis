"""Continuous AtlasNet observation and a small detector-domain residual head."""
import torch
import torch.nn.functional as F
from torch import nn

from study import MODEL, ORIGINAL, CHECKPOINT, digest, read, THRESHOLD

REGION = 17
WINDOW_ZYX = (32,64,64)


def frozen_network(device):
    from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
    assert digest(CHECKPOINT) == read(ORIGINAL/"inference/settings.lock.json")["checkpoint_sha256"]
    pred=nnUNetPredictor(device=device, use_mirroring=False, verbose=False, allow_tqdm=False)
    pred.initialize_from_trained_model_folder(str(MODEL), ["all"], "checkpoint_final.pth")
    pred.network.load_state_dict(pred.list_of_parameters[0], strict=True)
    return pred.network.to(device).eval().requires_grad_(False)


def atlas_input(vol):
    """Convert axial native-ZXY input to RAS 1 mm approximate ZYX observer subvolumes."""
    zyx = vol.transpose(-2,-1).flip((-2,-1)).unsqueeze(1)
    normalized=(zyx.clamp(-70,259)-92.55467224121094)/51.93287658691406
    return F.interpolate(normalized,size=WINDOW_ZYX,mode="trilinear",align_corners=False)


def atlas_mask(mask):
    return F.interpolate(mask.transpose(-2,-1).flip((-2,-1)).unsqueeze(1).float(),
                         size=WINDOW_ZYX,mode="nearest")[:,0] > 0


def soft_peak(logits, mask):
    selected=logits[mask]
    assert selected.numel() >= 8
    k=min(max(8, selected.numel()//6),64)
    return torch.topk(selected,k).values.mean()


class DomainHead(nn.Module):
    """Adjust only the lesion channel using the 18 assembled AtlasNet logits."""
    def __init__(self):
        super().__init__()
        self.linear=nn.Linear(18,1)
        nn.init.zeros_(self.linear.weight)
        nn.init.zeros_(self.linear.bias)

    def forward(self, features):
        v = features.float()
        delta=6*torch.tanh(self.linear(v.clamp(-12,12)/4).squeeze(-1))
        return v[...,REGION]+delta

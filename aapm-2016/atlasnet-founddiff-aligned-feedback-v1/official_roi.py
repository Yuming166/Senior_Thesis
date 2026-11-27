"""Official nnU-Net forward, retaining the lesion logit before sigmoid."""
import argparse
import hashlib
import json
import os
from pathlib import Path

os.environ.setdefault("nnUNet_compile","false")
os.environ.setdefault("CUDNN_CONV_WSCAP_DBG","512")
import numpy as np
import torch
from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor

ROOT=Path(__file__).resolve().parent
BASE=ROOT.parent
MODEL=BASE/"models/AtlasNet-Tumors/nnUnet_resencM_trained_lesion_3_organs"
ORIGINAL=BASE/"atlasnet-founddiff-observer-audit-v1"
REGION=17


def predictor():
    lock=BASE/"atlasnet-ld-blind-v1"/"inference"/"settings.lock.json"
    with open(MODEL/"fold_all"/"checkpoint_final.pth","rb") as weights:
        assert hashlib.file_digest(weights,"sha256").hexdigest()==json.loads(lock.read_text())["checkpoint_sha256"]
    pred=nnUNetPredictor(tile_step_size=0.5,use_gaussian=True,use_mirroring=True,
                        perform_everything_on_device=False,device=torch.device("cuda"),
                        verbose=False,allow_tqdm=False)
    pred.initialize_from_trained_model_folder(str(MODEL),["all"],"checkpoint_final.pth")
    assert tuple(pred.allowed_mirroring_axes)==(0,1,2) and list(pred.configuration_manager.patch_size)==[160,112,128]
    return pred


def preprocess(pred,path):
    c=pred.configuration_manager
    pp=c.preprocessor_class(verbose=False)
    return pp.run_case([str(path)],None,pred.plans_manager,c,pred.dataset_json)[::2]


def native_logit(pred,model_logit,props):
    c=pred.configuration_manager
    spacing=np.asarray(props["spacing"])[list(pred.plans_manager.transpose_forward)]
    logit=c.resampling_fn_probabilities(model_logit,props["shape_after_cropping_and_before_resampling"],
                                       c.spacing,spacing)
    return logit[0]


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("case")
    parser.add_argument("arm")
    parser.add_argument("--input",type=Path)
    args=parser.parse_args()
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark=False
    limit=6*2**30/torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(limit)
    path=args.input or ORIGINAL/"inputs"/args.arm/(args.case+".nii")
    pred=predictor()
    data,props=preprocess(pred,path)
    print(args.case,args.arm,data.shape,flush=True)
    with torch.inference_mode():
        logits=pred.predict_logits_from_preprocessed_data(torch.from_numpy(data))[REGION:REGION+1].clone()
        mapped=native_logit(pred,logits,props)
    out=ROOT/"runs"/f"{args.case}_{args.arm}_official.npz"
    pending=out.with_suffix(".partial")
    with open(path,"rb") as src, open(pending,"wb") as dst:
        np.savez_compressed(dst,raw_native_cropped=mapped,bbox=props["bbox_used_for_cropping"],
                            source_sha256=hashlib.file_digest(src,"sha256").hexdigest())
    pending.replace(out)
    print(out,flush=True)


if __name__=="__main__":
    main()

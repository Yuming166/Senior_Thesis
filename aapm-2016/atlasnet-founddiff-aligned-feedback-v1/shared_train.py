"""Train one correction model on both real metastases in a joined native CT."""
import argparse
from pathlib import Path
from time import monotonic,sleep

import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from aligned import AlignedObserver,pooled
from official_roi import predictor,preprocess
from shared_common import ARMS, CHECKPOINTS, OUT, SEED, STEPS, TCIA, WARMUP, protocol, read, save, sha, write_rows
from shared_joint import write_ct
from verify import prior


class FeatureObserver(AlignedObserver):
    """Match the final full-resolution frozen decoder feature grid after window blending."""

    def features(self,edit):
        delta,low,high=self.replacement(edit)
        denominator=torch.zeros(self.roi_shape,dtype=torch.float32,device=self.device)
        result=None
        for tile in self.tiles:
            x=self.soften(delta,low,high,tile.slices,tile.input_matrices)[None,None].contiguous()
            fused=None
            for dims in self.mirrors:
                def view(v, axes=dims, indices=tile.indices):
                    values=[]
                    regional=tuple(v.shape[2+i]-1-indices[i] if i+2 in axes else indices[i] for i in range(3))
                    def gather(module, inputs, output):
                        assert tuple(output.shape[2:])==tuple(v.shape[2:])
                        values.append(output[0][:,regional[0],regional[1],regional[2]])
                    hook=self.network.decoder.stages[-1].register_forward_hook(gather)
                    try:
                        with torch.autocast("cuda"):
                            self.network(torch.flip(v,axes) if axes else v)
                    finally:
                        hook.remove()
                    assert len(values)==1
                    return values[0].float()
                part=checkpoint(view,x,use_reentrant=False) if x.requires_grad else view(x)
                fused=part if fused is None else fused+part
            if result is None:
                result=torch.zeros((fused.shape[0],*self.roi_shape),dtype=torch.float32,device=self.device)
            weighted=fused/len(self.mirrors)*tile.gaussian.float()
            index=(slice(None),*tile.output)
            result[index]=result[index].clone()+weighted
            denominator[tile.output]+=tile.gaussian.float()
        assert (denominator>0).all()
        averaged=result/denominator
        arr=averaged
        for axis,matrix in enumerate(self.out_matrices,start=1):
            arr=(arr.movedim(axis,-1)@matrix.T).movedim(-1,axis)
        return arr[:,self.roi_indices[0],self.roi_indices[1],self.roi_indices[2]]


def interval(box):
    return tuple(slice(a,b) for a,b in box)


def zyx(array):
    return np.ascontiguousarray(array.transpose(2,1,0)[:,::-1,::-1])


def relative_zyx(box,join):
    dx,dy,dz=box
    gx,gy,gz=join
    return (slice(dz.start-gz.start,dz.stop-gz.start),
            slice(gy.stop-dy.stop,gy.stop-dy.start),
            slice(gx.stop-dx.stop,gx.stop-dx.start))


def patch_info(card,model_base,ves,liver,affine):
    box=interval(card["support_xyz"])
    site=card["native_center_xyz"]
    radius=card["clinical_radius_pixels"]
    n=box[0].stop-box[0].start
    assert n==box[1].stop-box[1].start==52
    side=n+24
    sx,sy,sz=[float(np.linalg.norm(affine[:3,i])) for i in range(3)]
    x0,y0=box[0].start-12,box[1].start-12
    zc=round(site[2])
    pick=(slice(x0,x0+side),slice(y0,y0+side),slice(zc-2,zc+3))
    xx,yy=np.ogrid[x0:x0+side,y0:y0+side]
    dis=np.hypot((xx-site[0])*sx,(yy-site[1])*sy)
    dist3=np.abs(np.arange(zc-2,zc+3)-site[2])*sz
    center=(dis[None]<=max(2.5,min(8.,.65*radius*sx))) & (dist3[:,None,None]<=3.01)
    known=(dis[None]<=radius*sx+4)&(dist3[:,None,None]<=8.1)
    def t(a): return torch.as_tensor(np.ascontiguousarray(a),device=model_base.device)[None]
    native_data={k:t(np.moveaxis(np.asarray(j.dataobj[pick],dtype=np.float32),-1,0))
                 for k,j in model_base.images.items()}
    native_data.update(liver=t(np.moveaxis(liver[pick],-1,0)),vessel=t(np.moveaxis(ves[pick],-1,0)),
                       lesion=t(known))
    roi=np.zeros(model_base.images["fd"].shape,dtype=bool)
    roi[pick]=np.moveaxis(center,0,-1)
    taper=torch.minimum(torch.arange(1,n+1,device=model_base.device),torch.arange(n,0,-1,device=model_base.device)).float().div(3).clamp(max=1)
    return dict(card=card,context=native_data,mask=roi,taper=taper[:,None]*taper[None,:],box=box,
                center=t(center[:,12:-12,12:-12])[:,1:4])


class TrainingRegion:
    def __init__(self):
        self.cards=read(TCIA/"admin/真实转移灶恢复训练样本.json")
        self.case=self.cards[0]["case"]
        assert set(r["case"] for r in self.cards)=={"L229"} and self.case=="L229"
        self.device=torch.device("cuda")
        card=self.cards[0]
        paths={"raw":Path(card["source_low"]),"fd":Path(card["background"]),"ref":Path(card["full_reference"])}
        assert all(sha(p)==card["hashes"][p.name] for p in paths.values())
        self.paths=paths
        self.images={k:nib.load(p) for k,p in paths.items()}
        self.origin=self.images["fd"]
        assert all(a.shape==self.origin.shape and np.array_equal(a.affine,self.origin.affine) for a in self.images.values())
        liver_file=TCIA/"runs/founddiff/L229/segmentation.nii.gz"
        seg=nib.load(liver_file)
        config=read(predictor_model_dataset())
        assert sha(liver_file)==read(liver_file.with_name("complete.json"))["outputs_sha256"][liver_file.name]
        assert seg.shape==self.origin.shape and np.array_equal(seg.affine,self.origin.affine)
        native=np.asanyarray(seg.dataobj)
        liver=np.isin(native,config["labels"]["liver"])
        # No vessel annotation is used for this known location pilot.
        vessel=np.zeros_like(liver)
        self.items=[patch_info(r,self,vessel,liver,self.origin.affine) for r in self.cards]
        self.join=tuple(slice(min(i["box"][axis].start for i in self.items),max(i["box"][axis].stop for i in self.items)) for axis in range(3))
        self.join_input=self.gpu_volume(self.paths["fd"],self.join)
        self.ref_path=OUT/"inputs/joint/L229.nii"
        assert sha(self.ref_path)==read(self.ref_path.with_suffix(".json"))["sha256"]
        self.join_ref=self.gpu_volume(self.ref_path,self.join)
        self.index=[relative_zyx(i["box"],self.join) for i in self.items]
        self.observers=None
        for item in self.items:
            x=item["context"]
            x["ref_core"]=x["ref"][:,1:4]
            x["liver_core"]=x["liver"][:,1:4]
            x["lesion_core"]=x["lesion"][:,1:4]
            x["vessel_core"]=x["vessel"][:,1:4]

    def initialize_observers(self, features=False):
        start=monotonic()
        pred=predictor()
        current,props=preprocess(pred,self.paths["fd"])
        cls=FeatureObserver if features else AlignedObserver
        self.observers=[cls(pred,self.paths["fd"],props,current.shape[1:],self.join,i["mask"]) for i in self.items]
        del current
        print("observer windows",[len(x.tiles) for x in self.observers],"init seconds",round(monotonic()-start,2),flush=True)

    def gpu_volume(self,path,box):
        return torch.from_numpy(zyx(np.asanyarray(nib.load(path).dataobj[box],dtype=np.float32))).to(self.device)

    def data(self,idx):
        return self.items[idx]["context"]

    def predicts(self,model,idx):
        x=self.data(idx)
        return model(x["raw"],x["fd"])

    def pair(self,model):
        return [self.predicts(model,s) for s in range(len(self.items))]

    def joint(self,predicted):
        out=self.join_input.clone()
        for idx,slice_ in enumerate(self.index):
            patch=predicted[idx][0,:,12:-12,12:-12].transpose(-1,-2).flip((-2,-1))
            old=self.join_input[slice_]
            t=self.items[idx]["taper"]
            out[slice_]=old+(patch-old)*t
        return out

    @torch.no_grad()
    def endpoint(self,arm,step,model,elapsed,collect_logits=True):
        predicted=self.pair(model)
        merged=self.joint(predicted)
        base=self.origin.get_fdata(dtype=np.float32)
        base[self.join]=merged.detach().cpu().numpy()[:,::-1,::-1].transpose(2,1,0)
        name=f"{arm}_{step}" if isinstance(step,int) else step
        write_ct(name,self.case,base,self.origin,dict(training_known_position=True,single_model_updates=step,
                    source_low_sha256=sha(self.paths["raw"]),two_joint_scopes=True))
        rows=[]
        for n,p in enumerate(predicted):
            v=structure(self.data(n),p,self.items[n]["center"])
            roi=pooled(self.observers[n].forward(merged)).item() if collect_logits else ""
            rows.append(dict(arm=arm,step=step,lesion=self.cards[n]["lesion"],response=roi,
                      effective_update_seconds=elapsed,**{k:float(w) for k,w in v.items()}))
        return rows


def predictor_model_dataset():
    from shared_common import MODEL
    return MODEL/"dataset.json"


def fidelity(context,y):
    target=context["ref_core"]
    err=prior.core(y-target)/100
    w=.25+.75*prior.core(context["liver_core"])+2*prior.core(context["lesion_core"])+.75*prior.core(context["vessel_core"])
    edge=(err.diff(dim=-1).abs().mean()+err.diff(dim=-2).abs().mean())/2
    ew=(w[:,1:]+w[:,:-1])/2
    cross=(ew*err.diff(dim=1).abs()).sum()/ew.sum()
    return (w*err.abs()).sum()/w.sum()+.25*cross+.12*edge


def structure(ctx,y,c):
    d=prior.core(y-ctx["ref_core"])
    liver=prior.core(ctx["liver_core"]).bool()&~prior.core(ctx["lesion_core"]).bool()
    return dict(mae=d.abs().mean(),center_hu_mae=d[c].abs().mean(),background_hu_mae=d[liver].abs().mean(),
                xy_hu_mae=(d.diff(dim=-1).abs().mean()+d.diff(dim=-2).abs().mean())/2,
                z_hu_mae=d.diff(dim=1).abs().mean())


def init(region,arm):
    torch.manual_seed(SEED)
    model=prior.Correction().to(region.device)
    opt=torch.optim.AdamW(model.parameters(),lr=.0005,weight_decay=.0001)
    checkpoint=OUT/"admin/common_warmup.pt"
    if arm=="fidelity" and not checkpoint.exists():
        for s in range(WARMUP):
            i=s%2
            opt.zero_grad(set_to_none=True)
            fidelity(region.data(i),region.predicts(model,i)).backward()
            opt.step()
        temp=checkpoint.with_suffix(".part")
        torch.save(dict(model=model.state_dict(),optimizer=opt.state_dict()),temp)
        temp.replace(checkpoint)
    else:
        deadline=monotonic()+120
        while not checkpoint.exists():
            if monotonic()>deadline:
                raise TimeoutError(checkpoint)
            sleep(2)
        state=torch.load(checkpoint,weights_only=True,map_location=region.device)
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
    return model,opt


def save_weights(arm,step,model,opt,elapsed,filename=None):
    to=OUT/"runs"/arm
    to.mkdir(parents=True,exist_ok=True)
    path=to/(filename or str(step)+".pt")
    torch.save(dict(model=model.state_dict(),optimizer=opt.state_dict(),update=step,elapsed=elapsed),path)
    return path


def task_loss(region,arm,idx,student,targets):
    observer=region.observers[idx]
    if arm=="response":
        value=pooled(observer.forward(student))
        deficit=F.relu(targets[idx]-value)
        return .002*F.smooth_l1_loss(deficit,torch.zeros_like(deficit),beta=1),value.detach()
    prediction=observer.features(student)
    target,scales=targets[idx]
    return .08*((prediction-target).abs()/scales).mean(),None


def run(arm):
    protocol()
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark=False
    torch.backends.cuda.matmul.allow_tf32=False
    r=TrainingRegion()
    model,opt=init(r,arm)
    if arm!="fidelity":
        r.initialize_observers(features=arm=="features")
        with torch.no_grad():
            if arm=="response":
                targets=[pooled(t.forward(r.join_ref)).detach() for t in r.observers]
            else:
                targets=[(f,(f.std(dim=1,keepdim=True,unbiased=False)+.2)) for f in [t.features(r.join_ref).detach() for t in r.observers]]
        print(arm,"targets ready",flush=True)
    rows=[]
    curves=[]
    duration=0.
    for step in range(0,STEPS+1):
        if step:
            index=(step-1)%2
            feedback=arm!="fidelity" and (step-1)%8==(step-1)//8%2
            torch.cuda.synchronize()
            t=monotonic()
            opt.zero_grad(set_to_none=True)
            if feedback:
                both=r.pair(model)
                loss,resp=task_loss(r,arm,index,r.joint(both),targets)
                preservation=fidelity(r.data(index),both[index])
                base_grad,=torch.autograd.grad(preservation,both[index])
                task_grad=list(torch.autograd.grad(loss,both,allow_unused=True))
                grads=[g if g is not None else torch.zeros_like(v) for g,v in zip(task_grad,both)]
                ratio=float(grads[index].norm()/base_grad.norm().clamp_min(1.e-7))
                grads[index]=grads[index]+base_grad
                torch.autograd.backward(both,grads)
            else:
                preservation=fidelity(r.data(index),r.predicts(model,index))
                loss=preservation.new_zeros(())
                total=preservation
                resp=None
                ratio=0.
                total.backward()
            opt.step()
            torch.cuda.synchronize()
            tm=monotonic()-t
            duration+=tm
            rows.append(dict(arm=arm,step=step,site=r.cards[index]["lesion"],active_task=int(feedback),
                preservation=float(preservation.detach()),task_loss=float(loss.detach()),grad_ratio=ratio,
                response=float(resp) if resp is not None else "",seconds=tm,total_seconds=duration))
            if feedback or step%50==0:
                print(arm,step,rows[-1],flush=True)
        if step in CHECKPOINTS:
            save_weights(arm,step,model,opt,duration)
            curves.extend(r.endpoint(arm,step,model,duration,collect_logits=arm!="fidelity"))
            write_rows(OUT/"results"/(arm+"_updates.csv"),rows)
            write_rows(OUT/"results"/(arm+"_curves.csv"),curves)
    save(OUT/"admin"/(arm+"_trained.json"),dict(arm=arm,updates=STEPS,update_seconds=duration,
             feedback_calls=sum(q["active_task"] for q in rows),weight_sha256=sha(OUT/"runs"/arm/"300.pt"),
             paired_reference_in_training_only=True))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("arm",choices=ARMS)
    run(p.parse_args().arm)

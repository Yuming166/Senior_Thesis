"""Continue fidelity-only training to the measured update-time budget of each feedback arm."""
from time import monotonic,sleep
import torch

from shared_common import OUT,STEPS,read,protocol,save,sha,write_rows
from shared_train import TrainingRegion,fidelity,init,save_weights


def run():
    protocol()
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark=False
    torch.backends.cuda.matmul.allow_tf32=False
    r=TrainingRegion()
    model,opt=init(r,"fidelity")
    q=torch.load(OUT/"runs/fidelity/300.pt",map_location=r.device,weights_only=True)
    model.load_state_dict(q["model"])
    opt.load_state_dict(q["optimizer"])
    current=q["elapsed"]
    updates=STEPS
    model_times={}
    while len(model_times)<2:
        choices={arm:OUT/"admin"/(arm+"_trained.json") for arm in ("response","features") if arm not in model_times}
        available=[(a,read(p)["update_seconds"]) for a,p in choices.items() if p.is_file()]
        if not available:
            sleep(4)
            continue
        for arm,budget in sorted(available,key=lambda v:v[1]):
            if budget<current:
                # If a shorter arm appears later, restart from the identical checkpoint.
                model.load_state_dict(q["model"])
                opt.load_state_dict(q["optimizer"])
                current=q["elapsed"]
                updates=STEPS
            while current<budget:
                torch.cuda.synchronize()
                start=monotonic()
                for _ in range(10):
                    idx=updates%2
                    opt.zero_grad(set_to_none=True)
                    fidelity(r.data(idx),r.predicts(model,idx)).backward()
                    opt.step()
                    updates+=1
                torch.cuda.synchronize()
                current+=monotonic()-start
                if updates%2500==0:
                    print(arm,updates,current,budget,flush=True)
            name="fidelity_match_"+arm
            file=save_weights(name,updates,model,opt,current,filename="time_matched.pt")
            record=r.endpoint("fidelity",name,model,current,collect_logits=False)
            write_rows(OUT/"results"/(name+"_curves.csv"),record)
            model_times[arm]=dict(requested_seconds=budget,update_seconds=current,
                           updates=updates,weight_sha256=sha(file))
            save(OUT/"admin"/"equal_time.json",model_times)
            print(name,model_times[arm],flush=True)


if __name__=="__main__":
    run()

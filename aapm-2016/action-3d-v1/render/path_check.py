"""Separate the effect of pre-final steering from the terminal-step term on fixed first site per patient."""
import numpy as np
import torch
import run
from guide import band,make_guide
@torch.inference_mode()
def main():
    with np.load(run.PRIOR/'data/scenes.npz') as z:
        vol=z['vols'];site=z['site'].astype(str);case=z['case'].astype(str);sx=z['sx'];sy=z['sy']
    with np.load(run.OUT/'matched/outcomes.npz') as z:p=z['proposal']
    ref=np.load(run.OUT/'matched/images.npy',mmap_mode='r')
    rows=[]
    device='cuda:3'
    torch.cuda.set_per_process_memory_fraction(.06,device=device);torch.set_num_threads(2)
    for pat in np.unique(case):
        i=np.flatnonzero(case==pat)[0];sp=np.array([sx[i],sy[i]]).astype(float)
        q=torch.tensor(vol[i],device=device);noise=run.noise_for(site[i],run.old.PRIMARY_SEED,device)
        model=run.old.strong.load_for(pat,device)
        with torch.autocast('cuda',dtype=torch.float16):
            state=run.decompose(model,q,noise)
            for k in range(3):
                g=np.array([make_guide(band(w,sp),pair,sp)[0] for w,pair in zip(vol[i],p[i,:,k])])
                terminal=run.invert(model,state,g,sp,pre_weight=0.)
                full=ref[i,:,k+1]
                for j in range(3):
                    diff=np.abs(full[j]-terminal[j])
                    rows.append(dict(病例=pat,位置=site[i],场景编号=j,候选序位=k+1,
                                     最后两步对仅最后一步_整幅最大差HU=float(diff.max()),整幅平均差HU=float(diff.mean())))
    run.write(run.OUT/'末步与路径引导核查.csv',rows)
    v=[r['最后两步对仅最后一步_整幅最大差HU'] for r in rows]
    print(len(v),np.median(v),max(v),sum(a>1e-4 for a in v))
if __name__=='__main__':main()

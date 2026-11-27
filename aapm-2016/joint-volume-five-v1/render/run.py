from pathlib import Path
import argparse,csv,hashlib,json,sys,zlib
import numpy as np
import torch
from coupling import BASE,guide,tracked_centers,make_edges,coupling
import importlib.util
spec=importlib.util.spec_from_file_location('old_denoising',BASE/'action-3d-v1/render/run.py')
legacy=importlib.util.module_from_spec(spec)
spec.loader.exec_module(legacy)
OUT=Path(__file__).resolve().parent
ROOT=OUT.parent
MODES=('standard','uncoupled','joint')

def write(path,rows):
    with path.open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def output(model,states,sp,unary,edges,dev,extra_scale=1.,jaw_check=False):
    """One simultaneous update of all five clean estimates before the final denoiser."""
    def adjust(clean,step_scale):
        est=np.stack([(s[2]+25*(c[:3]+c[3:])*.5)[:,0].cpu().numpy() for s,c in zip(states,clean)],axis=1)
        un=np.stack([guide.correction(unary[:,z,0],unary[:,z,1],est[:,z],sp) for z in range(len(states))],axis=1)
        across=np.stack([coupling(est[s],sp,edge) for s,edge in enumerate(edges)]) if edges is not None else 0.
        if jaw_check:
            alt=est[1].copy()
            alt[1]+=8*np.exp(-((guide.GRID[0]-32)**2+(guide.GRID[1]-32)**2)/16)
            test[step_scale]=float(np.max(abs(coupling(alt,sp,edges[1])[2]-across[1,2])))
        d=(step_scale/25.*(un+extra_scale*across)).astype('float32')
        tensors=[torch.as_tensor(d[:,z,None],device=dev) for z in range(len(states))]
        return [c+torch.cat((t,t)) for c,t in zip(clean,tensors)]
    test={}
    pre=adjust([s[4] for s in states],.5)
    a,b=legacy.old.strong.TIMES[-2:]
    last=[model.pred(legacy.next_v(s[3],c,a,b),s[1],s[0],s[5]) for s,c in zip(states,pre)]
    final=adjust(last,1.)
    images=np.stack([(s[2]+25*(c[:3]+c[3:])*.5)[:,0].cpu().numpy() for s,c in zip(states,final)],axis=1)
    return images,test

@torch.inference_mode()
def main(seed,dev):
    p=ROOT/'data/input.npz'
    with np.load(p) as f:
        v=f['vols'];meta={k:f[k] for k in ['case','site','sx','sy','conditions']}
    n,sc,z,H,W=v.shape;assert (sc,z,H,W)==(3,7,65,65)
    folder=OUT/seed;folder.mkdir(parents=True,exist_ok=True)
    salt=legacy.old.PRIMARY_SEED if seed=='primary' else legacy.old.REPEAT_SEED
    oldfolder=BASE/'joint-volume-v1/render'/seed
    archived={mode:np.load(oldfolder/(mode+'.npy'),mmap_mode='r') for mode in ['standard','uncoupled']}
    archived_tracks=np.load(oldfolder/'metadata.npz')['tracked']
    condition=list(meta['conditions']);assert condition==['empty','nodules','vessel']
    ims={m:np.lib.format.open_memmap(folder/(m+'.partial.npy'),'w+',np.float32,shape=(n,3,5,65,65)) for m in MODES}
    qcs=[];pert=[];props=np.empty((n,3,5,2,2))
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(.08,device=dev)
    for case in np.unique(meta['case']):
        model=legacy.old.strong.load_for(case,dev)
        for i in np.flatnonzero(meta['case']==case):
            site=str(meta['site'][i])
            sp=np.array([meta['sx'][i],meta['sy'][i]],dtype=float)
            measured=v[i]
            anchors=legacy.old.propose(measured[:,3],sp)[:,0]
            bands=np.stack([guide.band(x,sp) for x in measured])
            tracked=np.stack([tracked_centers(b[1:-1],pair,sp) for b,pair in zip(bands,anchors)])
            np.testing.assert_array_equal(tracked[:,1:-1],archived_tracks[i])
            props[i]=tracked
            unary=np.stack([[guide.make_guide(b[z:z+3],pair,sp)[0] for z,pair in enumerate(pts)] for b,pts in zip(bands,tracked)])
            q=[torch.as_tensor(np.ascontiguousarray(measured[:,j:j+3]),device=dev) for j in range(5)]
            noise=[legacy.noise_for(site if j==2 else site+'::plane'+str(j-2),salt,dev) for j in range(5)]
            with torch.autocast(device_type='cuda',dtype=torch.float16):
                states=[legacy.decompose(model,p,t) for p,t in zip(q,noise)]
                ims['standard'][i]=np.stack([legacy.invert(model,s,None,sp) for s in states],axis=1)
                unc,_=output(model,states,sp,unary,None,dev)
                ims['uncoupled'][i]=unc
                for mode in ['standard','uncoupled']:
                    np.testing.assert_allclose(ims[mode][i,:,1:-1],archived[mode][i],rtol=0,atol=2.e-5)
                edges=[make_edges(e[1:-1],b[1:-1],pts,sp) for e,b,pts in zip(measured,bands,tracked)]
                check=i%24==0
                if check:
                    zero,_=output(model,states,sp,unary,edges,dev,extra_scale=0)
                    assert np.array_equal(unc,zero)
                result,sensitivity=output(model,states,sp,unary,edges,dev,jaw_check=check)
                ims['joint'][i]=result
                delta=result-unc
                for j in range(3):
                    for k in range(5):
                        qcs.append(dict(case=case,site=site,condition=condition[j],zmm=(k-2)*2,
                                        mean_abs_change=float(np.abs(delta[j,k]).mean()),
                                        max_abs_change=float(np.abs(delta[j,k]).max()),
                                        mean_signed_change=float(delta[j,k].mean())))
                if check:pert.append(dict(case=case,site=site,step3=sensitivity[.5],step4=sensitivity[1.]))
        print(seed,case,flush=True)
    for name,im in ims.items():
        assert np.isfinite(im).all()
        im.flush()
        (folder/(name+'.partial.npy')).replace(folder/(name+'.npy'))
    assert max(t['step4'] for t in pert)>.01
    write(folder/'qc.csv',qcs);write(folder/'direct-coupling-test.csv',pert)
    np.savez_compressed(folder/'metadata.npz',**meta,tracked=props,seed=salt)
    print(seed,'COMPLETE',flush=True)
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('seed',choices=['primary','repeat'])
    parser.add_argument('dev')
    args=parser.parse_args()
    main(args.seed,args.dev)

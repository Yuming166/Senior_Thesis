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
MODES=('standard','uncoupled','joint','twin','wrong')

def write(path,rows):
    with path.open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def output(model,states,sp,unary,edges,dev,extra_scale=1.,jaw_check=False):
    """One simultaneous update of all three clean estimates before the final denoiser."""
    def adjust(clean,step_scale):
        est=np.stack([(s[2]+25*(c[:3]+c[3:])*.5)[:,0].cpu().numpy() for s,c in zip(states,clean)],axis=1)
        un=np.stack([guide.correction(unary[:,z,0],unary[:,z,1],est[:,z],sp) for z in range(3)],axis=1)
        across=np.stack([coupling(est[s],sp,edge) for s,edge in enumerate(edges)]) if edges is not None else 0.
        if jaw_check:
            alt=est[1].copy()
            alt[0]+=8*np.exp(-((guide.GRID[0]-32)**2+(guide.GRID[1]-32)**2)/16)
            test[step_scale]=float(np.max(abs(coupling(alt,sp,edges[1])[1]-across[1,1])))
        d=(step_scale/25.*(un+extra_scale*across)).astype('float32')
        tensors=[torch.as_tensor(d[:,z,None],device=dev) for z in range(3)]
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
    n,sc,z,H,W=v.shape;assert (sc,z,H,W)==(3,5,65,65)
    folder=OUT/seed;folder.mkdir(parents=True,exist_ok=True)
    salt=legacy.old.PRIMARY_SEED if seed=='primary' else legacy.old.REPEAT_SEED
    oldfolder=BASE/'action-3d-v1/render/matched'
    if seed=='repeat':oldfolder=oldfolder/'seed2'
    reference=np.load(oldfolder/'images.npy',mmap_mode='r')
    corr=np.load(oldfolder/'outcomes.npz')['proposal']
    condition=list(meta['conditions']);assert condition==['empty','nodules','vessel']
    with (BASE/'action-evidence-v2/policy/negative_context_mapping.csv').open(encoding='utf-8-sig') as f:
        index={str(s):i for i,s in enumerate(meta['site'])}
        donor={r['site']:(index[r['donor']],int(r['donor_condition_index'])) for r in csv.DictReader(f)}
    ims={m:np.lib.format.open_memmap(folder/(m+'.partial.npy'),'w+',np.float32,shape=(n,3,3,65,65)) for m in MODES}
    qcs=[];pert=[];props=np.empty((n,3,3,2,2))
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(.10,device=dev)
    for case in np.unique(meta['case']):
        model=legacy.old.strong.load_for(case,dev)
        for i in np.flatnonzero(meta['case']==case):
            site=str(meta['site'][i])
            sp=np.array([meta['sx'][i],meta['sy'][i]],dtype=float)
            five=v[i]
            anchors=legacy.old.propose(five[:,2],sp)[:,0]
            assert np.array_equal(anchors,corr[i,:,0])
            bands=np.stack([guide.band(x,sp) for x in five])
            tracked=np.stack([tracked_centers(b[1:4],pair,sp) for b,pair in zip(bands,anchors)])
            props[i]=tracked
            unary=np.stack([[guide.make_guide(b[z:z+3],pair,sp)[0] for z,pair in enumerate(pts)] for b,pts in zip(bands,tracked)])
            q=[torch.as_tensor(np.ascontiguousarray(five[:,j:j+3]),device=dev) for j in range(3)]
            noise=[legacy.noise_for(site if j==1 else site+'::plane'+str(j-1),salt,dev) for j in range(3)]
            with torch.autocast(device_type='cuda',dtype=torch.float16):
                states=[legacy.decompose(model,p,t) for p,t in zip(q,noise)]
                ims['standard'][i]=np.stack([legacy.invert(model,s,None,sp) for s in states],axis=1)
                unc,_=output(model,states,sp,unary,None,dev)
                ims['uncoupled'][i]=unc
                np.testing.assert_allclose(ims['standard'][i,:,1],reference[i,:,0],rtol=0,atol=1e-5)
                np.testing.assert_allclose(unc[:,1],reference[i,:,1],rtol=0,atol=2e-5)
                di,cj=donor[site]
                ev={'joint':five[:,1:4], 'twin':five[[0,2,1],1:4],
                    'wrong':np.broadcast_to(v[di,cj,1:4],(3,3,65,65))}
                for mode, evidence in ev.items():
                    edges=[make_edges(e,b[1:4],pts,sp) for e,b,pts in zip(evidence,bands,tracked)]
                    check=mode=='joint' and i%24==0
                    if check:
                        zero,_=output(model,states,sp,unary,edges,dev,extra_scale=0)
                        assert np.array_equal(unc,zero)
                    result,sensitivity=output(model,states,sp,unary,edges,dev,jaw_check=check)
                    ims[mode][i]=result
                    delta=result-unc
                    for j in range(3):
                        for k in range(3):
                            qcs.append(dict(case=case,site=site,mode=mode,condition=condition[j],zmm=(k-1)*2,
                                            mean_abs_change=float(np.abs(delta[j,k]).mean()),max_abs_change=float(np.abs(delta[j,k]).max()),
                                            mean_signed_change=float(delta[j,k].mean())))
                    if check:pert.append(dict(case=case,site=site,step3=sensitivity[.5],step4=sensitivity[1.]))
                assert np.array_equal(ims['joint'][i,0],ims['twin'][i,0])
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
    p=argparse.ArgumentParser();p.add_argument('seed',choices=['primary','repeat']);p.add_argument('dev')
    args=p.parse_args();main(args.seed,args.dev)

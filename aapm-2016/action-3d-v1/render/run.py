from pathlib import Path
import csv, json, sys, argparse, zlib
import numpy as np
import torch
from guide import band,make_guide,correction,GRID

OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[1]; PRIOR=ROOT/'action-evidence-v2'
sys.path.insert(0,str(PRIOR/'render'))
import render as old

MODES=('matched','wrong','center','twin')

def noise_for(site,salt,dev):
    rng=np.random.default_rng(zlib.crc32((site+'::'+salt).encode()))
    return torch.as_tensor(rng.standard_normal((1,1,65,65)).astype(np.float32),device=dev).expand(3,-1,-1,-1)

def next_v(v,clean,a,b):
    return b**.5*clean+(1-b)**.5*(v-a**.5*clean)/(1-a)**.5

def decompose(model,q,noise):
    m,ctx=model.cond(q)
    m2=torch.cat((m,m)); ctx=torch.cat((ctx,ctx))
    v=torch.cat((noise,-noise))
    for a,b in zip(old.strong.TIMES[:2],old.strong.TIMES[1:3]):
        ac=torch.full((6,1,1,1),a,device=q.device)
        clean=model.pred(v,ctx,m2,ac)
        v=next_v(v,clean,a,b)
    a,b=old.strong.TIMES[-2:]
    third=model.pred(v,ctx,m2,torch.full((6,1,1,1),a,device=q.device))
    core=q[:,1:2]+50*m
    fourth_level=torch.full((6,1,1,1),b,device=q.device)
    return m2,ctx,core,v,third,fourth_level

def invert(model,state,guide,sp,pre_weight=.5):
    m2,ctx,core,v,third,fourth_level=state
    a,b=old.strong.TIMES[-2:]
    def guide_step(clean,weight):
        if guide is None:return clean
        img=(core+25*(clean[:3]+clean[3:])*.5)[:,0].cpu().numpy()
        d=correction(guide[:,0],guide[:,1],img,sp).astype('float32')
        t=torch.as_tensor(d[:,None],device=v.device)*(weight/25)
        return clean+torch.cat((t,t))
    pre_final=next_v(v,guide_step(third,pre_weight),a,b)
    fourth=model.pred(pre_final,ctx,m2,fourth_level)
    fourth=guide_step(fourth,1.)
    return (core+25*(fourth[:3]+fourth[3:])*.5)[:,0].float().cpu().numpy()

def map_for(mode,v,donor):
    if mode=='matched':return v
    actual=v.copy()
    if mode=='wrong':
        actual[:,[0,2]]=donor[[0,2]][None]
    elif mode=='center':
        actual[:,0]=actual[:,1];actual[:,2]=actual[:,1]
    elif mode=='twin':
        actual[:,0]=v[[0,2,1],0];actual[:,2]=v[[0,2,1],2]
    return actual

def write(name,rows):
    with name.open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

@torch.inference_mode()
def main(tag,dev):
    oldfolder=PRIOR/'render'
    sel='' if tag=='primary' else 'seed2'
    salt=old.PRIMARY_SEED if tag=='primary' else old.REPEAT_SEED
    with np.load(PRIOR/'data/scenes.npz') as f:
        v=f['vols'];meta={k:f[k] for k in ('case','site','sx','sy','conditions')}
    with np.load(oldfolder/sel/'outcomes.npz') as f:
        p=f['proposal'];valid=f['valid'];old_score=f['score'];old_xy=f['xy']
    assert valid.all()
    n=len(v); idx={str(s):i for i,s in enumerate(meta['site'])}
    with (PRIOR/'policy/negative_context_mapping.csv').open(encoding='utf-8-sig') as f:
        donor={r['site']:(idx[r['donor']],int(r['donor_condition_index'])) for r in csv.DictReader(f)}
    scores={}; xy={}; im={}; qc={}; folder={}
    for mode in MODES:
        folder[mode]=OUT/mode/sel;folder[mode].mkdir(parents=True,exist_ok=True)
        scores[mode]=np.zeros_like(old_score);xy[mode]=np.zeros_like(old_xy)
        im[mode]=np.lib.format.open_memmap(folder[mode]/'images.partial.npy','w+',np.float32,shape=(n,3,4,65,65))
        qc[mode]=[]
    prior_img=np.load(oldfolder/'images.npy',mmap_mode='r') if tag=='primary' else None
    old_all=(np.lib.format.open_memmap(OUT/'old_seed2_images.partial.npy','w+',np.float32,shape=(n,3,4,65,65)) if tag=='repeat' else None)
    torch.set_num_threads(2);torch.cuda.set_per_process_memory_fraction(.09,device=dev)
    for case in np.unique(meta['case']):
        model=old.strong.load_for(case,dev)
        for i in np.flatnonzero(meta['case']==case):
            site=str(meta['site'][i]);sp=np.array([meta['sx'][i],meta['sy'][i]],dtype=float)
            proposals=old.propose(v[i,:,1],sp)
            assert np.array_equal(proposals,p[i])
            noise=noise_for(site,salt,dev)
            q=torch.tensor(v[i],device=dev)
            with torch.autocast(device_type='cuda',dtype=torch.float16):
                state=decompose(model,q,noise)
                std=invert(model,state,None,sp)
            if prior_img is not None:np.testing.assert_allclose(std,prior_img[i,:,0],atol=1e-5,rtol=0)
            mask=np.hypot(old.topology.ix*sp[0],old.topology.iy*sp[1])<=12
            other,dt=donor[site]
            for mode in MODES:
                cv=map_for(mode,v[i],v[other,dt])
                cb=[band(w,sp) for w in cv]
                imgs=np.empty((3,4,65,65),dtype='float32');imgs[:,0]=std
                for k in range(3):
                    fields=[];bc=[];sh=[]
                    for j in range(3):
                        g,x=make_guide(cb[j],p[i,j,k].copy(),sp);fields.append(g);bc.append(x[0]);sh.append(x[1])
                    with torch.autocast(device_type='cuda',dtype=torch.float16):
                        imgs[:,1+k]=invert(model,state,np.array(fields),sp)
                    dist=np.stack([np.linalg.norm((GRID[None]-pair[:,:,None,None])*sp[None,:,None,None],axis=1).min(0) for pair in p[i,:,k]])
                    ch=imgs[:,1+k]-std
                    for j in range(3):
                        qc[mode].append(dict(site=site,condition=str(meta['conditions'][j]),rank=k+1,
                              bridge_credibility=bc[j],max_track_shift_mm=sh[j],max_change_hu=float(np.abs(ch[j]).max()),
                              max_change_beyond_12mm=float(np.abs(ch[j][dist[j]>12]).max(initial=0)),
                              mean_change_hu=float(ch[j].mean()),mean_abs_change_hu=float(np.abs(ch[j]).mean())))
                sj,pt,qt=old.topology.judge(imgs.reshape(-1,65,65),*sp,mask)
                scores[mode][i]=sj.reshape(3,4);xy[mode][i]=np.stack((pt,qt),axis=1).reshape(3,4,2,2)
                np.testing.assert_allclose(scores[mode][i,:,0],old_score[i,:,0],atol=.00005,rtol=0)
                assert np.array_equal(xy[mode][i,:,0],old_xy[i,:,0])
                im[mode][i]=imgs
            assert np.array_equal(im['twin'][i,0],im['matched'][i,0])
            if old_all is not None:
                old_all[i,:,0]=std
                for k in range(3):
                    w,_=old.weight_for(p[i,:,k],sp)
                    old_all[i,:,k+1]=old.strong.synth(model,q,noise,center=torch.tensor(w,device=dev))[:,0].cpu().numpy()
                js,pt,qt=old.topology.judge(old_all[i].reshape(-1,65,65),*sp,mask)
                np.testing.assert_allclose(js.reshape(3,4),old_score[i],atol=.00005,rtol=0)
                assert np.array_equal(np.stack((pt,qt),axis=1).reshape(3,4,2,2),old_xy[i])
        print(tag,case,flush=True)
    if old_all is not None:
        old_all.flush();del old_all
        (OUT/'old_seed2_images.partial.npy').replace(OUT/'old_seed2_images.npy')
    for mode in MODES:
        target=folder[mode]
        im[mode].flush(); del im[mode]
        (target/'images.partial.npy').replace(target/'images.npy')
        write(target/'physics.csv',qc[mode])
        with (target/'outcomes.partial.npz').open('wb') as f:
            np.savez_compressed(f,**meta,valid=valid,proposal=p,score=scores[mode],xy=xy[mode],seed=salt)
        (target/'outcomes.partial.npz').replace(target/'outcomes.npz')
    print('COMPLETE',tag,flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('tag',choices=['primary','repeat']);ap.add_argument('dev')
    ar=ap.parse_args();main(ar.tag,ar.dev)

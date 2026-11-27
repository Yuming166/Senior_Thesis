from pathlib import Path
import time,os,json
import diffusion as d
import torch,nibabel as nib,numpy as np
torch.set_num_threads(3)
d.T=d.T.cuda()
torch.cuda.set_per_process_memory_fraction(.08)
def main():
    modes=['genA','genB']
    for c in d.cases:
        p=d.qdir/f'{c}.nii'; a=nib.load(p);im=np.asarray(a.dataobj)
        fold=1-d.cases.index(c)%2
        w=torch.load(d.models/f'fold{fold}.pt',map_location='cpu',weights_only=True)
        assert c not in w['train'] and len(w['train'])==5
        net=d.Net()
        net.load_state_dict(w['weights']);net=net.eval().to(device='cuda',memory_format=torch.channels_last)
        dirs=[d.r/m/'ct' for m in modes]
        for path in dirs:path.mkdir(parents=True,exist_ok=True)
        if all((path/p.name).exists() for path in dirs):continue
        dst=[np.empty_like(im) for _ in modes];start=time.monotonic()
        for z in range(im.shape[-1]):
            idx=np.clip([z-1,z,z+1],0,im.shape[-1]-1)
            v=np.ascontiguousarray(np.stack([im[:,:,k] for k in idx])[None],dtype='float32')
            q=torch.from_numpy(v).cuda()
            generator=torch.Generator().manual_seed(int(c[1:])*10000+z)
            noise=torch.randn((1,1,im.shape[0],im.shape[1]),generator=generator).cuda()
            for i,mode in enumerate(['A','B']):
                out=d.generate(net,q,noise,mode)[0,0].cpu().numpy()
                assert np.isfinite(out).all()
                dst[i][:,:,z]=np.clip(np.rint(out),-32768,32767).astype(np.int16)
        for path,ar in zip(dirs,dst):
            partial=path/(c+'.partial.nii')
            nib.save(nib.Nifti1Image(ar,a.affine,a.header.copy()),partial);partial.replace(path/p.name)
            j=path/f'{c}.json'
            if not j.exists(): j.symlink_to(p.with_suffix('.json'))
        print('render',c,round(time.monotonic()-start,2),flush=True)
if __name__=='__main__':main()

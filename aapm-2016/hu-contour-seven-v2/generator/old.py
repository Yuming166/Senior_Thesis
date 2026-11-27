"""Publish reference arm through the unchanged original sampler with all 14 anchors."""
from pathlib import Path
import os, sys, json, tempfile
sys.dont_write_bytecode=True
import torch, numpy as np, nibabel as nib
H=Path(__file__).resolve().parent
D=H.parent.parent
V=D/'hu-agent-paired-v3/generator'
S=D/'hu-oracle-seven-v1/sites/sites.json'
sys.path.insert(0,str(V))
import paired

def anchors():
    cases=json.loads(S.read_text())['cases']
    out={}
    for case in paired.CASES:
        out[case]=[]
        for row in cases.get(case,[]):
            for place in ('target','sham'):
                p='' if place=='target' else 'sham_'
                out[case].append(dict(id=row['id']+'@'+place,x=row[p+'x'],y=row[p+'y'],z=row['z'],radius_mm=row['radius_mm'],planes=row['planes'],action='protect'))
    return out

def init():
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision('high')
    torch.backends.cudnn.benchmark=False
    dev=torch.device('cuda:0')
    torch.cuda.set_per_process_memory_fraction(.055,dev)
    return dev

def link(case,arm,base):
    loc=H/f'{case}-{arm}.nii.gz';q=H/f'{case}-{arm}-qc.json'
    if not loc.exists():loc.symlink_to(base)
    assert os.path.samefile(loc,base)
    paired.save_json(q,dict(case=case,arm=arm,actions=0,changed_voxels=0,changed_voxels_outside_control_support=0,max_abs_delta_hu=0,baseline_path=str(base),output=str(loc),output_sha256=paired.sha(base),storage='symbolic link to V3 baseline'))

def main():
    device=init()
    folds=paired.weights_audit()
    method=paired.sha(V/'method-and-folds.json')
    for case,rows in sorted(anchors().items(),key=lambda kv:(bool(kv[1]),kv[0])):
        bas=V/f'{case}-baseline.nii.gz'
        if not rows:
            for arm in ('old','uniform','adaptive'):link(case,arm,bas)
            continue
        q=H/f'{case}-old-qc.json'
        if q.exists():continue
        m=paired.strong.load_for(case,device)
        with tempfile.TemporaryDirectory(dir=H) as dt:
            dt=Path(dt)
            for s in ('baseline.nii.gz','baseline-qc.json'):(dt/f'{case}-{s}').symlink_to(V/f'{case}-{s}')
            paired.OUT=dt
            paired.guided(case,rows,paired.sha(S),m,device,method,folds[case])
            qc=json.loads((dt/f'{case}-guided-qc.json').read_text())
            loc=H/f'{case}-old.nii.gz'
            os.replace(dt/f'{case}-guided.nii.gz',loc)
            qc.update(arm='old',storage='full generated volume',output=str(loc))
            paired.save_json(q,qc)
            print('published',case,'old',flush=True)

if __name__=='__main__':main()

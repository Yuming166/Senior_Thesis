"""Site-level agreement for the geometry transitions above. Actions fixed at rank one."""
import numpy as np
from log_reader import HERE, MODES, primary_scores, geometry, load_meta, save

def main():
    cases,sites,truth,sp=load_meta()
    events={}
    for seed in ('primary','repeat'):
        for reader in ['LoG','Hessian']:
            observed={}
            for a in MODES:
                if reader=='LoG':
                    d=np.load(HERE/f'peaks_{seed}_{a}.npz')
                    score,xy=d['score'], d['xy']
                else:
                    score,xy=primary_scores(seed,a)
                g,_=geometry(xy,score,truth,sp)
                observed[a]=g[:,1]
            for a in MODES[1:]:
                events[a,reader,seed,'gain']=observed[a]&~observed['standard']
                events[a,reader,seed,'loss']=~observed[a]&observed['standard']
    outcome=[]
    for a in MODES[1:]:
        for typ in ['gain','loss']:
            for seed in ('primary','repeat','双种子交集'):
                def get(reader):
                    if seed=='双种子交集':
                        return events[a,reader,'primary',typ]&events[a,reader,'repeat',typ]
                    return events[a,reader,seed,typ]
                l,h=get('LoG'),get('Hessian')
                outcome.append(dict(动作=a,转变=typ,种子=seed,LoG=int(l.sum()),Hessian=int(h.sum()),
                                    两观察者同一位置均同意=int((h&l).sum()),任一观察者=int((h|l).sum()),
                                    重合位置='|'.join(sites[h&l].astype(str))))
    save('几何转变跨观察者与种子复核.csv',outcome)
    for r in outcome:
        if r['动作']=='matched':print(r)
if __name__=='__main__':main()

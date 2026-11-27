import csv
import numpy as np
from check_geometry import BASE, acceptable, save

def run():
    with np.load(BASE/'data/scenes.npz', allow_pickle=False) as f:
        sites,cs,cond,truth=(f[k] for k in ('site','case','conditions','xy_truth'))
        spacing=np.column_stack((f['sx'],f['sy']))[:,None,None,None,None,:]
    with (BASE/'policy/decisions.csv').open(encoding='utf-8-sig') as f:
        decisions={(z['policy'],z['site'],z['condition']):z for z in csv.DictReader(f)}
    n=len(sites)
    names=['standard','first_edit','center','matched','wrong','matched_model_wrong']
    env={}
    for label,folder in [('首种子','render'),('复验种子','render/seed2')]:
        with np.load(BASE/folder/'outcomes.npz', allow_pickle=False) as z:
            assert np.array_equal(z['site'],sites) and np.array_equal(z['conditions'],cond)
            geom=acceptable(z['xy'],truth[:,None,None,:,:],spacing)&(z['score']>-99)
            if label=='首种子': pp=z['proposal']
            else: assert np.array_equal(pp,z['proposal'])
            env[label]=(z['score'],geom)
    result=[]
    transitions=[]
    for label,(score,geom) in env.items():
        base=geom[:,:,0]
        for policy in names:
            dr=[[decisions[policy,str(site),str(c)] for c in cond] for site in sites]
            acts=np.array([[int(x['action']) for x in rr] for rr in dr])
            gs=np.take_along_axis(geom,acts[...,None],axis=2)[:,:,0]
            ss=np.take_along_axis(score,acts[...,None],axis=2)[:,:,0]
            if label=='首种子':
                np.testing.assert_allclose(ss,[[float(x['score']) for x in rr] for rr in dr])
                assert np.array_equal(gs,[[bool(int(x['geo'])) for x in rr] for rr in dr])
            for rule in ['shared','separate']:
                cut=np.array([[float(x['threshold_'+rule]) for x in rr] for rr in dr])
                alarm=ss>cut
                for i,(s,case) in enumerate(zip(sites,cs)):
                    transitions.append(dict(seed=label,rule=rule,policy=policy,site=s,case=case,
                              geo_gain=int(gs[i,1] and not base[i,1]),geo_loss=int(base[i,1] and not gs[i,1])))
                result.append({'种子':label,'阈值':rule,'策略':policy,
                               '纠正':int((gs[:,1]&~base[:,1]).sum()),'移错':int((base[:,1]&~gs[:,1]).sum()),
                               '净纠正':int(gs[:,1].sum()-base[:,1].sum()),'正确且报警':int((gs[:,1]&alarm[:,1]).sum()),
                               '标准正确且报警_同组阈':int((base[:,1]&(score[:,1,0]>cut[:,1])).sum()),
                               '空背景报警':int(alarm[:,0].sum()),'血管任意报警':int(alarm[:,2].sum()),'血管同位误拆':int((gs[:,2]&alarm[:,2]).sum())})
    save('固定动作及阈值的双种子复验.csv',result)
    save('双种子几何迁移明细.csv',transitions)
    for r in result:
        if r['种子']=='复验种子' and r['阈值']=='separate':print(r)
if __name__=='__main__':run()

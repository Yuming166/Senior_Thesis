"""Patient-level independent scoring and location tracking for every unmatched component."""
from audit import DATA, STUDY, MODELS, atlas, stored_arm, source, z_positions, write, read, refs
from collections import defaultdict
import json
import math
import numpy as np

def run():
    anchors=json.loads((DATA/'hu-oracle-seven-v1/sites/sites.json').read_text())['cases']
    patients=sorted(p.name.split('.')[0] for p in (DATA/'detectors-v1/ct').glob('L*.nii'))
    assert len(patients)==10
    cases=[];local=[];identities=[]
    official={}
    for arm in ('previous','review'):
        official[arm]={(r['case'],r['model'],int(r['component'])):r for r in read(source(arm)/'cad/results/scored_candidates.csv') if r['arm']==stored_arm(arm)}
    for case in patients:
        for model in MODELS:
            arms={}
            for arm in ('previous','review'):
                comps,matches,shape=atlas(arm,case,model)
                arms[arm]=(comps,matches)
                off=official[arm]
                assert set(comps)=={i for c,m,i in off if c==case and m==model}
                for i,p in comps.items():
                    record=off[case,model,i]
                    assert matches.get(i,'')==record['matched_lesion']
                    assert max(abs(p['x']-float(record['x'])),abs(p['y']-float(record['y'])),abs(p['zmm']-float(record['z_mm'])))<1e-5
                false=set(comps)-set(matches)
                cases.append(dict(case=case,model=model,arm=arm,matched=len(matches),unmatched=len(false),component_count=len(comps)))
                for mark in anchors.get(case,[]):
                    g=refs[mark['id']]
                    sx,sy=map(float,(g['sx'],g['sy']))
                    radius=mark['radius_mm'];x,y=mark['sham_x'],mark['sham_y']
                    zr=float(g['z_mm']);zseries=z_positions(case)
                    zs={float(zseries[mark['z']+k]) for k in mark['planes']}
                    fives=[];broad=[]
                    for i in false:
                        p=comps[i]
                        if math.hypot((p['x']-x)*sx,(p['y']-y)*sy)>radius:continue
                        if p['zmm'] in zs:fives.append(i)
                        if abs(p['zmm']-zr)<=max(3,min(8,radius)):broad.append(i)
                    local.append(dict(case=case,site=mark['id'],arm=arm,model=model,five_count=len(fives),wide_count=len(broad),five_ids=','.join(map(str,sorted(fives))),wide_ids=','.join(map(str,sorted(broad)))))
            p0,m0=arms['previous'];p1,m1=arms['review']
            def components(d):
                if not d:return np.empty(0,int),np.empty(0,int)
                return np.concatenate([r['vox'] for r in d.values()]),np.concatenate([np.full(len(r['vox']),i) for i,r in d.items()])
            va,ia=components(p0);vb,ib=components(p1)
            _,r,c=np.intersect1d(va,vb,assume_unique=True,return_indices=True)
            edges=set(zip(ia[r],ib[c]))
            for i in set(p1)-set(m1):
                before={x for x,j in edges if j==i}
                if not before or set(m0.get(x,'') for x in before)!={''}:
                    identities.append(dict(case=case,model=model,status='unmatched_with_old_match' if before else 'new_disjoint',old_ids='|'.join(map(str,sorted(before))),old_labels='|'.join(sorted({m0.get(x,'') for x in before})),new_id=i,x=p1[i]['x'],y=p1[i]['y'],z_mm=p1[i]['zmm']))
            for i in set(p0)-set(m0):
                if any(x==i for x,j in edges):continue
                identities.append(dict(case=case,model=model,status='vanished_disjoint',old_ids=i,old_labels='',new_id='',x=p0[i]['x'],y=p0[i]['y'],z_mm=p0[i]['zmm']))
    write('实测整卷未匹配成分.csv',cases)
    write('实测七背景宽窄容差.csv',local)
    if not identities:identities=[dict(case='',model='',status='none',old_ids='',old_labels='',new_id='',x='',y='',z_mm='')]
    write('未匹配成分位置追踪.csv',identities)
    lines=['原始掩膜按26邻域重新分组，十名患者全部逐模型与冻结评分对齐。']
    for arm in ('previous','review'):
        total=[sum(r['unmatched'] for r in cases if (r['arm'],r['model'])==(arm,m)) for m in ('clip_universal','liver_lesions','liver_vessels')]
        narrow={r['site'] for r in local if r['arm']==arm and r['five_count']}
        wide={r['site'] for r in local if r['arm']==arm and r['wide_count']}
        lines.append(f'{arm} 全卷报警（CLIP/肝病灶/血管肿瘤）{total}，窄口径 {len(narrow)}/7，宽口径 {len(wide)}/7 ({",".join(sorted(wide))})。')
    lines.append(f'新出现且与任何旧分割无交叠的未匹配成分 {sum(r["status"]=="new_disjoint" for r in identities)} 个，完全消失 {sum(r["status"]=="vanished_disjoint" for r in identities)} 个。')
    from audit import OUT
    (OUT/'独立核验摘要.txt').write_text('\n'.join(lines)+'\n')
    print('\n'.join(lines),flush=True)
if __name__=='__main__':run()

"""Post-lock mechanism audit of all fixed seed pairs without retuning nomination or thresholds."""
import argparse
import itertools
import re
from common import OUT,STUDY,DATA,PREV,coords,load,locked,hypotheses,parse_tuple,read,write,Vessels
from pathlib import Path
import hashlib
import nibabel as nib
import numpy as np

def packet():
    locked()
    b=STUDY/'blind'
    decision=next(r for r in read(b/'解盲后逐位置决策.csv') if (r['位置编号'],r['位置类别'])==('L291_3','target'))
    aid=decision['匿名编号']
    manifest=load(b/'admin/materials.json')
    s=Path(manifest['packet'])/aid
    geom=load(b/'admin/coordinates.json')[aid]
    geom['native_center_xyz']=(np.array(geom['native_crop_start_xyz'])+np.array(geom['shape_zyx'][::-1])//2).tolist()
    assert np.array_equal(geom['native_center_xyz'],coords('L291','L291_3'))
    for name in ['native.npz','pairs.csv','saddles.csv','extrema.csv','cross_sections.csv','support_layers.csv','thresholds.csv']:
        assert hashlib.sha256((s/name).read_bytes()).hexdigest()==manifest['files'][aid+'/'+name]
    return s,geom,decision

def match_close(notes):
    # Euclidean radius 3 mm for a descriptive 'near centre' count only.
    # ±2 native slices uses the same five-plane local metric used for negative controls.
    for r in notes:
        r['near3_mm']=int(r['dist3_mm']<=3)
        r['within_five_layers_xy_radius']=int(r['within'] and r['axial_mm']<=4)
    for key in ['near3_mm','within_five_layers_xy_radius']:
        p={r['official'] for r in notes if r['seed']=='P' and r[key]}
        q={r['official'] for r in notes if r['seed']=='Q' and r[key]}
        possible=any(a!=b for a,b in itertools.product(p,q))
        for r in notes:
            r['both_'+key]=int(possible)
    return notes

def run():
    s,g,decision=packet()
    obs=load(STUDY/'blind/locked_observations.json')['observations']
    obs=next(r for r in obs if r['anon_id']==decision['匿名编号'])
    (OUT/'锁定的相邻区域盲读摘录.txt').write_text('\n\n'.join(f'{k}\n{v}' for k,v in obs.items())+'\n')
    center=np.array(g['native_center_xyz'])
    v=Vessels('L291')
    start=np.array(g['native_crop_start_xyz'])
    with np.load(s/'native.npz') as packed:
        native=packed['LD']
        index=tuple(slice(int(a),int(a+b)) for a,b in zip(start,native.shape[::-1]))
        ct=nib.load(DATA/'detectors-v1/ct/L291.nii')
        assert np.array_equal(native,np.asarray(ct.dataobj[index]).T)
        assert np.array_equal(v.mask[index].T,packed['vessel_hard'])
        assert np.allclose(v.prob[index].T,packed['vessel_probability'],rtol=0,atol=1e-6)
        assert np.allclose(v.spacing,packed['spacing_xyz_mm'])
        assert np.array_equal(packed['offsets'],np.arange(-8,9))
    e=[]
    for r in read(s/'extrema.csv'):
        pos=center+parse_tuple(r['relative_zyx'])[::-1]
        notes=hypotheses(pos,pos,v.spacing)[:2]
        e.extend(dict(**r,official=n['official'],d3_mm=n['dist3_mm'],within=n['within'],near3_mm=int(n['dist3_mm']<=3)) for n in notes)
    write('屏蔽前后极值与官方标记.csv',e)
    hypo=[]; m=[]; summary=[]
    source=read(s/'pairs.csv'); saddles=read(s/'saddles.csv')
    previous_file=OUT/'上轮盲读种子与本轮血管覆盖.csv'
    if previous_file.is_file():
        previous=read(previous_file)
        for pr in previous:
            at=next((t for t in e if t['polarity']=='high' and t['relative_zyx']==pr['relative_zyx']),{})
            pr['current_unmasked_extremum']=at.get('eligible_before','False')
            pr['current_screened_extremum']=at.get('eligible_after','False')
            pr['current_fixed_pairs']=','.join(r['pair'] for r in source if pr['relative_zyx'] in [r['p'],r['q']])
        write('上轮盲读种子与本轮血管覆盖.csv',previous)
    measure_fields=['signed_p_HU','signed_q_HU','saddle_HU','dip_HU','states','path_mm','path_frac_core','path_frac_margin','path_max_vessel_prob','path_min_liver_edge_mm']
    named={r['pair']:','.join(k for k in ['ld_transition','candidate_comparison','vessel_assessment','boundary_assessment'] if r['pair'] in obs[k].lower()) for r in source}
    for pair in source:
        name=pair['pair']
        p,q=[center+parse_tuple(pair[k])[::-1] for k in ('p','q')]
        nr=match_close(hypotheses(p,q,v.spacing))
        for r in nr:
            coord=p if r['seed']=='P' else q
            sample=v.sample(coord)
            hypo.append(dict(pair=name,reader_named_in=named[name],relative_zyx=pair[r['seed'].lower()],**r,**sample))
        for r in saddles:
            if r['pair']!=name:continue
            op=next(x for x in saddles if x['pair']==name and x['sigma_mm']==r['sigma_mm'] and x['arm']==r['arm'] and x['mode']==('tube_open' if r['mode'].startswith('tube_') else 'open'))
            m.append(dict(pair=name,reader_named_in=named[name],sigma_mm=r['sigma_mm'],mode=r['mode'],arm=r['arm'],**{k:r[k] for k in measure_fields},
                          J_to_S_by_mask=sum(a=='J' and b=='S' for a,b in zip(op['states'],r['states'])),
                          D_after_connected_domain=int('D'in r['states'] and 'D' not in op['states'])))
        for sc in sorted({r['sigma_mm'] for r in saddles if r['pair']==name}):
            for mode in ['open','core_mask','core_and_margin','tube_open','tube_core_mask']:
                here={r['arm']:r for r in m if r['pair']==name and r['sigma_mm']==sc and r['mode']==mode}
                states=[here[k]['states'] for k in 'ABC']
                dep=[float(here[k]['dip_HU']) for k in 'ABC' if here[k]['dip_HU']!='']
                summary.append(dict(pair=name,reader_named_in=named[name],either_seed_3mm=int(any(z['near3_mm'] for z in nr)),
                                    both_near3_mm=nr[0]['both_near3_mm'],both_five_layers=nr[0]['both_within_five_layers_xy_radius'],
                                    both_wide=nr[0]['both_within'],sigma_mm=sc,domain=mode,LD=here['LD']['states'],A=states[0],B=states[1],C=states[2],
                                    thresholds_with_candidate_state_difference=sum(len(set(t))>1 for t in zip(*states)),
                                    candidate_dip_range_HU=round(max(dep)-min(dep),3) if dep else '',
                                    any_mask_disconnect=int(any(here[k]['D_after_connected_domain'] for k in ['LD','A','B','C'])),
                                    any_J_to_S_by_mask=int(any(here[k]['J_to_S_by_mask'] for k in ['LD','A','B','C']))))
    write('本轮全部固定种子与双灶几何容差.csv',hypo)
    write('各候选固定端点与屏蔽前后三维通路.csv',m)
    sectname='cross_section_summary.csv'
    if (s/sectname).exists():
        mf=load(STUDY/'blind/admin/materials.json')
        key=decision['匿名编号']+'/'+sectname
        assert hashlib.sha256((s/sectname).read_bytes()).hexdigest()==mf['files'][key]
        sec=read(s/sectname)
        write('同一组织截面强度鞍谷对照.csv',sec)
    armmap=next(r['options'] for r in load(STUDY/'blind/admin/map.json') if r['anon_id']==decision['匿名编号'])
    (OUT/'印证空间分析的匿名臂映射.json').write_text(__import__('json').dumps(armmap,ensure_ascii=False,indent=2)+'\n')
    write('各假设按空间域和尺度的分界对照.csv',summary)
    print('anon ID',decision['匿名编号'],'\nreader\n',obs)
    for pair in source:
        name=pair['pair']
        print(name,[(r['seed'],r['official'],r['dist3_mm'],r['within'],r['near3_mm'],r['vessel_probability'],r['dist_to_nearest_mask_voxel_mm']) for r in hypo if r['pair']==name])
    print('by extent',[(pol,lid,stage,sum(r['polarity']==pol and r['official']==lid and r[stage]=='True' and r['within'] for r in e)) for pol in ['low','high'] for lid in ['L291_3','L291_1'] for stage in ['eligible_before','eligible_after']])
    return source,hypo,summary
if __name__=='__main__':
    from common import official_masks,old
    print('official masks',official_masks())
    print('old seeds',old())
    run()

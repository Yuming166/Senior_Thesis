from independent import *
from collections import Counter
E=S/'evaluation'
loc=read(O/'independent_localizations.csv')
primary=read(E/'七灶逐模型定位毫米.csv')
look={(r['arm'],r['model'],r['lesion']):r for r in loc}
for s in primary:
    v=look.get((s['arm'],s['model'],s['lesion']))
    assert bool(v)==bool(int(s['detected']))
    if v:
        assert s['candidate']==v['id']
        assert max(abs(float(s[k])-float(v[f])) for k,f in [('xy_mm','xy'),('z_mm','z'),('dist3d_mm','d')])<.00051
assert len(primary)==4*3*7
local=read(E/'配对背景区报警.csv')
vol=read(O/'independent_background_mask.csv')
volby={(r['arm'],r['model'],r['pair']):r for r in vol}
cand=read(O/'independent_background_candidates.csv')
for s in local:
    k=s['arm'],s['model'],s['pair']
    nr=volby[k]
    subset=[c for c in cand if (c['arm'],c['model'],c['pair'])==k]
    assert (int(s['centers_5']),int(s['centers_match_tolerance']))==(sum(r['layer5']=='True' for r in subset),sum(r['matchwide']=='True' for r in subset))
    assert s['new_voxels_vs_baseline']==nr['newbase'] and s['new_voxels_vs_old']==nr['newold'] and s['positive_voxels']==nr['n']
assert len(local)==len(vol)==4*3*7
whole=read(E/'全卷成分相对无引导及旧保护的变化.csv')
sparsevents=read(O/'independent_component_events.csv')
for s in whole:
    same=[r for r in sparsevents if all(r[key]==s[key] for key in ['case','model','arm','reference'])]
    assert int(s['new_disjoint_unmatched'])==sum(int(r['born_unmatched']) for r in same)
    assert int(s['gone_disjoint_unmatched'])==sum(int(r['vanished_unmatched']) for r in same)
print('Verified independent scores/locations for 84 site/model/study arms, 84 matched site/model/study arms, and 96 whole-volume pairs.')

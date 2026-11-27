"""Independent administrative integrity tests after packaging. No changes to any reader files."""
import csv
import json
from collections import defaultdict
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from freeze import verified
from prepare import PRIOR,ADMIN,load,sha
manifest,packet,maprows=verified()
oldm=load(PRIOR/'admin/materials.json');oldrows=load(PRIOR/'admin/map.json')
bykey={(r['case'],r['id'],r['place']):r for r in oldrows}
oldchosen={(case,r['id'],r['place']):r['action'] for case,rr in load(PRIOR/'decoded_actions.json')['cases'].items() for r in rr}
n_pairs=n_locations=n_sections=0
for r in maprows:
    key=(r['case'],r['id'],r['place']);old=bykey[key]
    assert r['options'][r['pending']]==oldchosen[key]
    assert r['anon_id'] not in {o['anon_id'] for o in oldrows}
    folder=packet/r['anon_id']
    with np.load(folder/'native.npz') as a,np.load(Path(oldm['packet'])/old['anon_id']/'native.npz') as o:
        assert all(np.array_equal(a[k],o[k]) for k in ('LD','liver_anatomy','spacing_xyz_mm','offsets'))
        for letter,action in r['options'].items():
            prev=next(k for k,v in old['options'].items() if v==action)
            assert np.array_equal(a[letter],o[prev])
        assert np.array_equal(a['vessel_core'],a['vessel_hard']|(a['vessel_probability']>=.65))
        assert not np.any(a['vessel_core']&a['vessel_uncertain'])
        assert np.all(a['vessel_probability']>=0) and np.all(a['vessel_probability']<=1)
    def rows(name):
        with (folder/name).open() as f:return list(csv.DictReader(f))
    pairs=rows('pairs.csv');n=len(pairs)
    saddles=rows('saddles.csv');thresholds=rows('thresholds.csv');sections=rows('cross_sections.csv')
    assert len(saddles)==n*2*5*4 and len(thresholds)==len(saddles)*5 and len(sections)==n*9*3
    assert len(rows('support_layers.csv'))==n*17*2 and len(rows('cross_section_summary.csv'))==n*3*2*4
    sgroup=defaultdict(dict)
    for sr in saddles:sgroup[sr['pair'],sr['sigma_mm'],sr['arm']][sr['mode']]=sr
    for g in sgroup.values():
        assert len({r['signed_p_HU'] for r in g.values()})==len({r['signed_q_HU'] for r in g.values()})==1
        for parent,child in [('open','core_mask'),('core_mask','core_and_margin'),('open','tube_open'),('tube_open','tube_core_mask'),('core_mask','tube_core_mask')]:
            if g[child]['saddle_HU']:
                assert g[parent]['saddle_HU'] and float(g[child]['saddle_HU'])<=float(g[parent]['saddle_HU'])+.001
    cuts=defaultdict(set)
    for sr in thresholds:cuts[sr['pair'],sr['sigma_mm'],sr['LD_fraction']].add(sr['threshold_HU'])
    assert all(len(s)==1 for s in cuts.values())
    for name in ('readout.txt','settings.json','pairs.csv','extrema.csv'):
        content=(folder/name).read_text()
        assert not any(k in content for k in ['target','sham','L067','L096','L143','L291',old['anon_id']])
    n_pairs+=n;n_sections+=len(sections);n_locations+=(n>0)
assert sha(ADMIN/'packet.tar')==manifest['packet_tar_sha256']
assert sha(ADMIN/'pre_read_rules.json')==manifest['method_attestation']
result={'locations':len(maprows),'locations_with_LD_pairs':n_locations,'proposed_pairs':n_pairs,'section_rows':n_sections,'source_permutation_grid_probability_lock_and_nested_domain_checks':True}
print(json.dumps(result))

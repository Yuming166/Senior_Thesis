"""Compile blind, separately recorded recommendations into generator-space control JSON."""
import hashlib,json
from pathlib import Path
p=Path(__file__).resolve().parents[1]
records=p/'records'
load=lambda file:json.loads(file.read_text())
people=load(records/'discovery.json')['cases']
anatomy=load(records/'anatomy.json')['cases']
chair=load(records/'consensus.json')['cases']
def instruction(region,action):
    q={'x':float(region['x']),'y':float(region['y']),'radius_mm':float(region['radius_mm']),'planes':sorted(set(map(int,region['planes']))),'action':action}
    assert 0<=q['x']<512 and 0<=q['y']<512 and .1<q['radius_mm']<=75
    assert q['planes'] and set(q['planes'])<=set(range(-2,3)) and len(q['planes'])==len(region['planes'])
    return q
def transform(group):return [instruction(r,{'strong':'protect','weak':'weak'}[r['kind']]) for r in group if r['kind'] in ('strong','weak')]
cases={}
for alias in ('U1','U2','U3','U4'):
    for r in chair[alias]:
        assert r['kind'] in ('strong','weak','mimic') and r['source_ids'] and r['reason']
    expected={role+':'+str(r['id']) for role,group in [('discovery',people[alias]),('anatomy',anatomy[alias])] for r in group}
    seen=[sid for r in chair[alias] for sid in r['source_ids']]
    assert set(seen)==expected and len(seen)==len(set(seen)),(alias,expected,seen)
    merged=transform(chair[alias])
    cases[alias]=dict(single=transform(people[alias]),multi_strong=[m for m in merged if m['action']=='protect'],multi_review=merged)
f=p/'locked/control.json'
with f.open('x') as out:json.dump({'cases':cases},out,ensure_ascii=False,indent=2)
names=['design.txt','render/method-lock.json','render/run.py','cad/run.py','locked/assemble.py','locked/control.json','evaluation/grade.py','evaluation/prepare_preference.py']
names+=[str(t.relative_to(p)) for t in sorted(records.glob('*.json'))]
manifest={name:hashlib.sha256((p/name).read_bytes()).hexdigest() for name in names}
with (p/'locked/freeze.json').open('x') as out:json.dump(manifest,out,indent=2,ensure_ascii=False)
print({k:{t:len(ar) for t,ar in v.items()} for k,v in cases.items()})

"""Lock an independently submitted observation sheet before releasing the pending letters."""
import argparse
import collections
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import tempfile
import time

HERE = Path(__file__).resolve().parent
ADMIN = HERE/'admin'

def encode(ob):
    return (json.dumps(ob,ensure_ascii=False,indent=2)+'\n').encode()

def digest(data):
    return hashlib.sha256(data).hexdigest()

def load(path):
    return json.loads(path.read_bytes())

def publish(path,data):
    with tempfile.NamedTemporaryFile(dir=path.parent,delete=False) as f:
        tmp=Path(f.name)
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    try:
        tmp.chmod(0o400)
        try:
            os.link(tmp,path)
        except FileExistsError:
            if path.read_bytes()!=data:
                raise ValueError(f'Conflicting frozen file {path.name}')
    finally:
        tmp.unlink()

def verified():
    manifest=load(ADMIN/'materials.json')
    packet=Path(manifest['packet'])
    for name,h in manifest['files'].items():
        if digest((packet/name).read_bytes())!=h:
            raise ValueError('Reader file changed '+name)
    for path,key in ((ADMIN/'map.json','map_sha256'),(ADMIN/'source_hashes.json','source_hashes_sha256'),
                     (HERE/'freeze.py','decoder_sha256'),(HERE/'reader_rules.txt','rules_sha256')):
        if digest(path.read_bytes())!=manifest[key]:
            raise ValueError('Frozen source mismatch '+path.name)
    for name,h in manifest['code'].items():
        if digest((HERE/name).read_bytes())!=h:
            raise ValueError('Frozen code changed '+name)
    rows=load(ADMIN/'map.json')
    assert len(rows)==len({r['anon_id'] for r in rows})==14
    return manifest,packet,rows

def validate(data,key,ids):
    items=json.loads(data)[key]
    if not isinstance(items,list) or len(items)!=len(ids) or {r.get('anon_id') for r in items}!=ids:
        raise ValueError(f'{key} incomplete or duplicated')
    fields=['ld_transition','candidate_comparison','vessel_assessment','boundary_assessment'] if key=='observations' else ['rationale']
    for row in items:
        if not all(isinstance(row.get(f),str) and row[f].strip() for f in fields):
            raise ValueError('Missing evidence in '+row['anon_id'])
        if key=='observations':
            support=row.get('supported')
            if not isinstance(support,list) or len(support) not in (1,2,3) or any(v not in ('A','B','C') for v in support) or len(set(support))!=len(support):
                raise ValueError('Invalid independent support set in '+row['anon_id'])
    return {r['anon_id']:r for r in items}

def release():
    manifest,packet,rows=verified()
    obs=(packet/'observations.final.json').read_bytes()
    validate(obs,'observations',{r['anon_id'] for r in rows})
    pending=encode({'pending_versions':[{'anon_id':r['anon_id'],'pending':r['pending']} for r in rows]})
    evidence={'observations_sha256':digest(obs),'pending_sha256':digest(pending),'materials_sha256':digest((ADMIN/'materials.json').read_bytes())}
    publish(HERE/'locked_observations.json',obs)
    publish(HERE/'observation_lock.json',encode(evidence))
    publish(packet/'pending_versions.json',pending)

def lock():
    manifest,packet,rows=verified()
    ev=load(HERE/'observation_lock.json')
    obs=(HERE/'locked_observations.json').read_bytes()
    if digest(obs)!=ev['observations_sha256'] or obs!=(packet/'observations.final.json').read_bytes() or digest((packet/'pending_versions.json').read_bytes())!=ev['pending_sha256'] or digest((ADMIN/'materials.json').read_bytes())!=ev['materials_sha256']:
        raise ValueError('Independent evidence changed')
    response=(packet/'decisions.json').read_bytes()
    results=validate(response,'decisions',{r['anon_id'] for r in rows})
    observed=validate(obs,'observations',{r['anon_id'] for r in rows})
    for row in rows:
        r=results[row['anon_id']]
        support=observed[row['anon_id']]['supported']
        if r.get('choice') not in support or (row['pending'] in support and r['choice']!=row['pending']) or r.get('reliable_difference')!=(len(support)<3):
            raise ValueError('Independent support or retention rule violated in '+row['anon_id'])
        if r.get('choice') not in ('A','B','C') or r.get('confidence') not in ('high','medium','low') or type(r.get('reliable_difference')) is not bool:
            raise ValueError('Invalid candidate or confidence in '+row['anon_id'])
        if not r['reliable_difference'] and (r['choice']!=row['pending'] or r['confidence']!='low'):
            raise ValueError('Tie rule violated in '+row['anon_id'])
    lock_info={'decision_sha256':digest(response),'observations_sha256':digest(obs),'materials_sha256':ev['materials_sha256'],
               'rules_sha256':manifest['rules_sha256'],'map_sha256':manifest['map_sha256'],'count':len(rows)}
    publish(HERE/'locked_decisions.json',response)
    publish(HERE/'decision_lock.json',encode(lock_info))

def decode():
    manifest,packet,rows=verified()
    lk=load(HERE/'decision_lock.json')
    for path,h in [(HERE/'locked_decisions.json',lk['decision_sha256']),(HERE/'locked_observations.json',lk['observations_sha256']),
                   (ADMIN/'map.json',lk['map_sha256']),(ADMIN/'materials.json',lk['materials_sha256'])]:
        if digest(path.read_bytes())!=h:
            raise ValueError('Locked source changed')
    d={r['anon_id']:r for r in load(HERE/'locked_decisions.json')['decisions']}
    obs={r['anon_id']:r for r in load(HERE/'locked_observations.json')['observations']}
    cases=collections.defaultdict(list)
    buf=io.StringIO()
    writer=csv.writer(buf)
    writer.writerow(['病例','位置编号','位置类别','匿名编号','待复核字母','最终字母','上一轮动作','最终动作','保留或更换','可靠差别','信心','低剂量过渡及层间变化','三候选比较','血管与不确定带','开放/屏蔽/局部通路和截面比较','独立同等首选','理由'])
    for m in sorted(rows,key=lambda r:(r['case'],r['id'],r['place']!='target')):
        aid=m['anon_id']
        previous=m['options'][m['pending']]
        choice=d[aid]['choice']
        final=m['options'][choice]
        decision='保留' if m['pending']==choice else '更换'
        cases[m['case']].append({'id':m['id'],'place':m['place'],'action':final,'anon_id':aid,'previous_action':previous,'pending_letter':m['pending'],'choice_letter':choice,'retained':choice==m['pending']})
        writer.writerow([m['case'],m['id'],m['place'],aid,m['pending'],choice,previous,final,decision,d[aid]['reliable_difference'],d[aid]['confidence'],obs[aid]['ld_transition'],obs[aid]['candidate_comparison'],obs[aid]['vessel_assessment'],obs[aid]['boundary_assessment'],','.join(obs[aid]['supported']),d[aid]['rationale']])
    publish(HERE/'解盲后逐位置决策.csv',buf.getvalue().encode('utf-8-sig'))
    publish(HERE/'decoded_actions.json',encode({'decision_sha256':lk['decision_sha256'],'observations_sha256':lk['observations_sha256'],'cases':dict(cases)}))

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('command', choices=['wait-observations','release','lock','decode'])
    cmd=parser.parse_args().command
    if cmd=='decode' and (HERE/'decoded_actions.json').exists():
        raise SystemExit('Actions already decoded and published')
    if cmd=='wait-observations':
        folder=Path(load(ADMIN/'materials.json')['packet'])
        for _ in range(21600):
            if (folder/'observations.final.json').is_file():
                release()
                break
            time.sleep(1)
        else:
            raise TimeoutError('No submitted observations within six hours')
    elif cmd=='release':
        release()
    elif cmd=='lock':
        lock()
    else:
        decode()

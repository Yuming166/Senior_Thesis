"""Verify the blind inputs and lock the original reader response prior to decoding."""
import argparse
import collections
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import tempfile

HERE = Path(__file__).resolve().parent
ADMIN = HERE/'admin'

def sha(b):
    return hashlib.sha256(b).hexdigest()

def encode(obj):
    return (json.dumps(obj, ensure_ascii=False, indent=2)+'\n').encode()

def load(path):
    return json.loads(path.read_bytes())

def publish(path, content):
    """Create an immutable copy atomically. Identical retries are safe."""
    with tempfile.NamedTemporaryFile(dir=path.parent,delete=False) as f:
        f.write(content)
        temporary=Path(f.name)
    try:
        temporary.chmod(0o400)
        try:
            os.link(temporary,path)
        except FileExistsError:
            if path.read_bytes()!=content:
                raise ValueError(f'Conflict with previously frozen {path.name}')
    finally:
        temporary.unlink()

def check_packet(materials, packet):
    for name,expected in materials['files'].items():
        if sha((packet/name).read_bytes())!=expected:
            raise ValueError('Material changed: '+name)
    if materials['rules_sha256']!=sha((packet/'README.txt').read_bytes()):
        raise ValueError('Rule digest mismatch')

def validate(obj, packet):
    source=load(packet/'response_template.json')['decisions']
    rows=obj['decisions']
    if [r.get('anon_id') for r in rows]!=[r['anon_id'] for r in source]:
        raise ValueError('Missing, duplicated or misordered positions')
    for row in rows:
        allowed={'action':{'old','base','new'},
            'sign':{'lower','higher','mixed','none','uncertain'},
            'edge':{'traceable','partial','none','uncertain'},
            'measurability':{'adequate','limited','unmeasurable'}}
        if any(row.get(k) not in values for k,values in allowed.items()):
            raise ValueError('Invalid structured field in '+row['anon_id'])
        layers=row['support_planes']
        if not isinstance(layers,list) or any(type(i) is not int or abs(i)>2 for i in layers) or len(set(layers))!=len(layers):
            raise ValueError('Invalid offsets in '+row['anon_id'])
        if any(not isinstance(row.get(k),str) or not row[k].strip() for k in ('evidence','alternative','rationale')):
            raise ValueError('Missing explanation in '+row['anon_id'])
        if row['action']=='new' and not(layers and row['sign'] in {'lower','higher'} and row['edge']=='traceable'):
            raise ValueError('Unsupported structured choice in '+row['anon_id'])
    return rows

def freeze(materials, folder):
    check_packet(materials,folder)
    response=(folder/'decisions.json').read_bytes()
    rows=validate(json.loads(response),folder)
    name='locked_decisions.json'
    manifest={'decision_file':name,'decision_sha256':sha(response),'number_of_positions':len(rows),
              'materials_sha256':sha((ADMIN/'materials.json').read_bytes()),
              'rules_sha256':materials['rules_sha256'],'map_sha256':materials['map_sha256']}
    publish(HERE/name,response)
    publish(HERE/'decision_lock.json',encode(manifest))

def decode(materials):
    lock=load(HERE/'decision_lock.json')
    response=(HERE/lock['decision_file']).read_bytes()
    mapping_bytes=(ADMIN/'map.json').read_bytes()
    if (sha(response)!=lock['decision_sha256'] or sha(mapping_bytes)!=lock['map_sha256']
        or sha((ADMIN/'materials.json').read_bytes())!=lock['materials_sha256'] or lock['rules_sha256']!=materials['rules_sha256']):
        raise ValueError('Locked digest mismatch')
    decisions={r['anon_id']:r for r in json.loads(response)['decisions']}
    mapping=json.loads(mapping_bytes)
    assert len(decisions)==len(mapping) and set(decisions)=={r['anon_id'] for r in mapping}
    cases=collections.defaultdict(list)
    evidence=io.StringIO()
    writer=csv.writer(evidence)
    writer.writerow(['病例','位置编号','位置类别','匿名编号','动作','有符号差异','支持层','边缘','可测性','独立观察','其它解释','选择原因'])
    for m in sorted(mapping,key=lambda r:(r['case'],r['id'],r['place']!='target')):
        r=decisions[m['anon_id']]
        cases[m['case']].append(dict(id=m['id'],place=m['place'],action=r['action'],anon_id=m['anon_id'],
                                    sign=r['sign'],support_planes=r['support_planes']))
        writer.writerow([m['case'],m['id'],m['place'],m['anon_id'],r['action'],r['sign'],
            ','.join(map(str,r['support_planes'])),r['edge'],r['measurability'],r['evidence'],r['alternative'],r['rationale']])
    publish(HERE/'解盲后逐位置决策.csv',evidence.getvalue().encode('utf-8-sig'))
    publish(HERE/'decoded_actions.json',encode({'decision_sha256':lock['decision_sha256'],'cases':dict(cases)}))

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('step',choices=['lock','decode'])
    parser.add_argument('--packet',type=Path)
    args=parser.parse_args()
    mats=load(ADMIN/'materials.json')
    if args.step=='lock':
        freeze(mats,args.packet or Path(mats['packet']))
    else:
        decode(mats)

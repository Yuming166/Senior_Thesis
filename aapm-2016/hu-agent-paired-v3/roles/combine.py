"""Freeze two independent readers' candidate decisions into native-grid instructions."""
import csv
import hashlib
import json
from pathlib import Path

root = Path(__file__).resolve().parents[1]
out = root / 'roles'


def load_reader(name):
    with (out / (name + '.csv')).open(encoding='utf-8-sig') as stream:
        entries = list(csv.DictReader(stream))
    rows = {r['id']: r for r in entries}
    assert len(rows) == len(entries)
    for r in rows.values():
        assert r['grade'] in {'strong','weak','none'} and r['reason'].strip(), r
        r['layers'] = {int(n) for n in r['planes'].split('|') if n.strip()}
        assert r['layers'] <= {-2,-1,0,1,2}
        assert bool(r['layers']) == (r['grade'] != 'none'), r
    return rows


def run():
    a, b = (load_reader(n) for n in ('quantitative','anatomy'))
    assert set(a) == set(b)
    arms, log, seen = {}, [], set()
    evidence = sorted((root/'candidates/cases').glob('L*.json'))
    assert len(evidence) == 10
    for file in evidence:
        case=file.stem
        candidates=json.loads(file.read_text())['candidates']
        arm=[]
        for c in candidates:
            cid=c['candidate_id']
            assert cid not in seen
            seen.add(cid)
            aa,bb=a[cid],b[cid]
            usable={l['offset'] for l in c['layers'] if l['available']}
            shared=sorted((aa['layers'] & bb['layers']) & usable)
            agree=any(j-i==1 for i,j in zip(shared,shared[1:]))
            strong = agree and aa['grade']==bb['grade']=='strong'
            layers = shared if strong else sorted((aa['layers'] | bb['layers']) & usable)
            action=('protect' if strong else 'weak') if layers else 'none'
            xyz = c['native_xyz']
            x,y,z = (xyz['x'],xyz['y'],xyz['z']) if isinstance(xyz,dict) else xyz
            detail=dict(id=cid,x=int(x),y=int(y),z=int(z),radius_mm=c['radius_mm'],
                        action=action,planes=layers)
            if layers:
                arm.append(detail)
            log.append(dict(case=case,**detail,quantitative=aa['grade'],anatomy=bb['grade'],
                            quantitative_reason=aa['reason'],anatomy_reason=bb['reason']))
        arms[case]=arm
    assert seen==set(a)
    locks=[root/'设计锁定.txt',out/'combine.py',out/'quantitative.csv',out/'anatomy.csv',
           root/'candidates/proposal_config.json',*evidence]
    freeze={str(f.relative_to(root)):hashlib.sha256(f.read_bytes()).hexdigest() for f in locks}
    (out/'ledger.json').write_text(json.dumps(log,ensure_ascii=False,indent=2))
    target=out/'guidance.json'
    temp=target.with_suffix('.partial')
    temp.write_text(json.dumps({'cases':arms},indent=2))
    freeze['roles/guidance.json']=hashlib.sha256(temp.read_bytes()).hexdigest()
    (out/'freeze.json').write_text(json.dumps(freeze,indent=2,ensure_ascii=False))
    temp.replace(target)


if __name__=='__main__':
    run()

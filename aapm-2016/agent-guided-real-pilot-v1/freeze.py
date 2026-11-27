import hashlib,json
from pathlib import Path
p=Path(__file__).resolve().parent
names=['control.json','方案.txt','records/reader_anatomy.json','records/reader_finding.json','records/复核_解剖.json','records/复核_发现.json','records/盲态会诊结论.txt','render/method.txt','render/run.py','evaluation/score.py']
controls=json.loads((p/names[0]).read_text())['cases']
assert set(controls)=={'A','B'}
for group in controls.values():
    for c in group:
        assert 0<=c['x']<=511 and 0<=c['y']<=511 and 0<c['radius_mm']<70
        assert c['action'] in ('protect','hold') and c['planes'] and set(c['planes'])<=set(range(-2,3))
manifest={name:hashlib.sha256((p/name).read_bytes()).hexdigest() for name in names}
with (p/'freeze.json').open('x') as f:
    json.dump(manifest,f,ensure_ascii=False,indent=2)

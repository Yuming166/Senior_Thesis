"""Freeze raw image-only reads and candidate coordinates first, then unlock matched reference scoring."""
from pathlib import Path
from hashlib import sha256
from datetime import datetime,timezone
import json,csv,subprocess,sys,math
from collections import Counter
from statistics import mean
ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT.parent.parent
ORIG=DATA/'blind-astra-v1'
def digest(path):
    return sha256(path.read_bytes()).hexdigest()
def j(path):
    return json.loads(path.read_text())
def dump(path, data):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data,indent=2,ensure_ascii=False)+'\n')
    tmp.replace(path)
def csvread(path):
    with path.open(encoding='utf-8-sig') as f: return list(csv.DictReader(f))
def csvwrite(path, data, keys):
    with path.open('w',encoding='utf-8-sig',newline='') as out:
        w=csv.DictWriter(out,fieldnames=keys)
        w.writeheader()
        w.writerows(data)
def freeze():
    sig=ROOT/'locked/lock.json'
    if sig.exists():
        for p,h in j(sig)['hashes'].items():
            assert digest(ROOT/p)==h
        return
    subprocess.run(['sha256sum','--status','-c','admin/frozen.sha256'],cwd=ROOT,check=True)
    plan=j(ROOT/'admin/plan.json')
    assert len(plan)==8
    manifest=j(ROOT/'admin/manifest.json')
    geometry=j(DATA/'astra-gptimage-paired-pilot-v1/inputs/manifest.json')
    panels={t['reader_z']:t['z_mm'] for t in geometry['panels']}
    sx,sy=geometry['native_spacing_xyz_mm'][:2]
    seen=[];eligible=[];files=['admin/frozen.sha256','admin/manifest.json','admin/plan.json','code/prompt.txt','code/schema.json','code/finalize.py']
    for u in plan:
        armid=u['id'];p=ROOT/'raw'/(armid+'.json')
        reply=j(p);log=ROOT/'raw'/reply['event_log'];events=[json.loads(l) for l in log.read_text().splitlines() if l.startswith('{')]
        assert any(e['type']=='turn.completed' for e in events)
        assert not any(e['type']=='turn.failed' for e in events)
        assert not any('fallback model' in json.dumps(e).lower() for e in events)
        assert reply['model_requested']=='gpt-6.2-astra' and reply['batch']==armid
        assert all(v['item']['type'] in ['agent_message','reasoning'] or (v['item']['type']=='error' and v['item'].get('message','').startswith('Falling back from WebSockets to HTTPS transport.')) for v in events if v.get('item'))
        image=ROOT/'reader'/u['images'][0]['file']
        assert reply['image_sha256']==[digest(image)] and reply['image_sha256'][0]==u['images'][0]['sha256']
        files.extend([str(p.relative_to(ROOT)),str(log.relative_to(ROOT)),str(image.relative_to(ROOT))])
        for ix,c in enumerate(reply['candidates']):
            assert all(type(c[k])==int for k in ['x','y','z','confidence'])
            assert c['z'] in panels and 0<=c['x']<=511 and 0<=c['y']<=511 and 1<=c['confidence']<=3
            seen.append(dict(candidate=f'{armid}.{ix+1}',alias=armid,**c,z_mm=panels[c['z']],sx=sx,sy=sy,merged_into=''))
    for c in sorted(seen,key=lambda c:(-c['confidence'],c['alias'],c['z'],int(c['candidate'].split('.')[-1]))):
        close=[]
        for k in eligible:
            if k['alias']!=c['alias']: continue
            dz=abs(c['z_mm']-k['z_mm'])
            d=math.sqrt((sx*(c['x']-k['x']))**2+(sy*(c['y']-k['y']))**2+dz**2)
            if dz<=8 and d<=10:close.append((d,k['candidate']))
        if close:c['merged_into']=min(close)[1]
        else:eligible.append(c)
    keys=['candidate','alias','z','x','y','confidence','observation','z_mm','sx','sy','merged_into']
    for name,vals in [('all',seen),('unique',eligible)]:
        path=ROOT/'locked'/f'{name}.csv';csvwrite(path,vals,keys);files.append(str(path.relative_to(ROOT)))
    dump(sig,dict(frozen_utc=datetime.now(timezone.utc).isoformat(),arms=len(plan),candidates=len(eligible),raw=len(seen),
                  files_opened_for_reference=0,hashes={s:digest(ROOT/s) for s in files}))
def score():
    sig=ROOT/'locked/lock.json';assert sig.exists()
    sys.path.insert(0,str(ORIG/'code'))
    from score import match
    locked=csvread(ROOT/'locked/unique.csv')
    manifest=j(ROOT/'admin/manifest.json')
    ref=[r for r in csvread(ORIG/'results/reference.csv') if r['case']=='L143']
    included={r['lesion'] for r in ref if 128<=int(r['instance'])<=131}
    assert len(included)==1
    rows=[];details=[]
    for alias,entry in manifest.items():
        a=entry['arm']
        for cutoff in [1,2,3]:
            pred=[dict(c,alias='S09') for c in locked if c['alias']==alias and int(c['confidence'])>=cutoff]
            hits=match(pred,ref,None)
            inslab=set(hits.values()) & included
            keys=[p['candidate'] for p in pred if p['candidate'] in hits and hits[p['candidate']] in included]
            for p in pred:
                if cutoff==1:
                    details.append(dict(arm=a,reader_id=alias,candidate=p['candidate'],z=p['z'],x=p['x'],y=p['y'],confidence=p['confidence'],matched=hits.get(p['candidate'],''),visual_evidence=p['observation']))
            rows.append(dict(arm=a,min_conf=cutoff,predictions=len(pred),slab_label_count=len(included),slab_hits=len(inslab),matched_ids='|'.join(sorted(inslab)),hit_confidence='|'.join(str(p['confidence']) for p in pred if p['candidate'] in keys),false_positives=len(pred)-len(hits),other_reference_matches='|'.join(sorted(set(hits.values())-included))))
    order={x:i for i,x in enumerate(['raw','quant1','fb1','repeat1','quant2','fb2','repeat2','routine'])}
    rows.sort(key=lambda r:(order[r['arm']],r['min_conf']))
    csvwrite(ROOT/'results/slab_scores.csv',rows,list(rows[0]))
    csvwrite(ROOT/'results/slab_lesion_candidates.csv',details,['arm','reader_id','candidate','z','x','y','confidence','matched','visual_evidence'])
    names=['原始低剂量','定量初稿一','反馈重试一','无反馈重抽一','定量初稿二','反馈重试二','无反馈重抽二','配对常规剂量']
    report=['Astra 对四层直接显示图的匿名盲读','',
            'Astra 只看第 128–131 层完整腹部图，窗位 70、窗宽 180。生成图按既有配准平移，使用模型输出的实际显示灰度。每版独立一次，全置信度为主要结果。四层内只有一处参考病灶 L143_3。误报为未匹配标记的候选。',
            '版本　提名数　四层内命中　未匹配数　命中置信度　置信度≥2的命中/未匹配']
    for a,i in order.items():
        p=next(r for r in rows if r['arm']==a and r['min_conf']==1)
        q=next(r for r in rows if r['arm']==a and r['min_conf']==2)
        report.append(f"{names[i]}　{p['predictions']}　{p['slab_hits']}/1　{p['false_positives']}　{p['hit_confidence'] or '—'}　{q['slab_hits']}/{q['false_positives']}")
    report.extend(['','本表只评价四层显示图。候选先行锁定，然后按既有空间容差做一对一匹配。两次生成与多次阅片来自同一例病人、同一目标。不能外推全卷病灶数。'])
    (ROOT/'results/四层显示图盲读结果.txt').write_text('\n'.join(report)+'\n')
    dump(ROOT/'results/provenance.json',dict(selection_lock=digest(sig),official_reference_sha256=digest(ORIG/'results/reference.csv'),matching_code_sha256=digest(ORIG/'code/score.py'),complete_utc=datetime.now(timezone.utc).isoformat()))
if __name__=='__main__':
    freeze()
    score()

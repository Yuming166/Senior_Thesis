"""Verify blind reads, freeze raw/pooled candidates, and score once the seal is complete."""
import argparse
import csv
import hashlib
import json
import math
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

BASE=Path(__file__).resolve().parent.parent
SCORING=BASE/'scoring'
LOCK=BASE/'locked'
PRIOR=BASE.parent/'blind-astra-v1'
ARMS=('raw','quant1','quant2','fb1','fb2','repeat1','repeat2','routine')
COMMON=('candidate','packet','alias','z','x','y','confidence','observation',
        'z_mm','instance','sx','sy','merged_into')
LEVELS=(1,2)
EXPECTED_ALIAS='S09'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def atomic(path,obj):
    target=path.with_suffix(path.suffix+'.tmp')
    target.write_text(json.dumps(obj,indent=2,ensure_ascii=False)+'\n')
    target.replace(path)


def table(path,rows,fields):
    tmp=path.with_suffix(path.suffix+'.tmp')
    with tmp.open('w',encoding='utf-8-sig',newline='') as out:
        w=csv.DictWriter(out,fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


def rows(path):
    with path.open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def response(p, hashes):
    raw=BASE/'raw'
    path=raw/(p['id']+'.json')
    out=read(path)
    assert out['batch']==p['id'] and out['model_requested']=='gpt-6.2-astra'
    assert [entry['sha256'] for entry in p['images']]==out['image_sha256']
    for entry in p['images']:
        image=BASE/'reader'/entry['file']
        assert digest(image)==entry['sha256']
        hashes[str(image.relative_to(BASE))]=entry['sha256']
    event=raw/out['event_log']
    assert event.parent==raw and event.name.startswith(p['id']+'.') and event.suffix=='.jsonl'
    messages=[json.loads(line) for line in event.read_text().splitlines() if line.lstrip().startswith('{')]
    assert sum(m['type']=='turn.completed' for m in messages)==1
    assert not any(m['type'] in ('turn.failed','tool.started','tool.completed') for m in messages)
    thread=[m['thread_id'] for m in messages if m['type']=='thread.started']
    assert len(thread)==1
    final=[]
    for m in messages:
        item=m.get('item')
        if item is None: continue
        kind=item['type']
        if kind=='agent_message' and m['type']=='item.completed': final.append(item['text'])
        elif kind=='error':
            assert item.get('message','').startswith('Falling back from WebSockets to HTTPS transport.')
        else:
            assert kind in ('agent_message','reasoning')
    assert final and json.loads(final[-1])['candidates']==out['candidates']
    if event.with_suffix('.txt').exists():
        assert read(event.with_suffix('.txt'))['candidates']==out['candidates']
    stderr=event.with_suffix('.stderr').read_text()
    status_lines=[line for line in stderr.splitlines() if line.strip()]
    status_lines += [m.get('message','') for m in messages if m['type']=='error']
    if any(re.search(r'default[-_ ]model|model[-_ ]default|unsupported model|fall(?:ing)?back model|'
                     r'fallback model|model.{0,40}(?:unsupported|not supported|not found|unavailable|fallback)|'
                     r'fall(?:ing)? back to.{0,45}model|using default metadata',line,re.I) for line in status_lines):
        raise ValueError(f"Model identity diagnostic in {event.name}; inspect prior to accepting.")
    reported={m[k] for m in messages for k in ('model','model_id') if isinstance(m.get(k),str)}
    assert all(model=='gpt-6.2-astra' for model in reported)
    for artifact in (path,event,event.with_suffix('.txt'),event.with_suffix('.stderr')):
        if artifact.is_file(): hashes[str(artifact.relative_to(BASE))]=digest(artifact)
    for c in out['candidates']:
        assert all(type(c[k]) is int for k in ('z','x','y','confidence'))
        assert p['start']<=c['z']<=p['stop'] and 0<=c['x']<512 and 0<=c['y']<512
        assert c['confidence'] in (1,2,3) and isinstance(c['observation'],str)
    return out['candidates'],thread[0],sorted(reported)


def merge(pool):
    keep=[]
    for c in sorted(pool,key=lambda v:(-v['confidence'],v['candidate'].split('.')[0],v['z'],int(v['candidate'].split('.')[-1]))):
        near=[]
        for k in keep:
            dz=abs(k['z_mm']-c['z_mm'])
            dist=math.hypot((k['x']-c['x'])*c['sx'],(k['y']-c['y'])*c['sy'],dz)
            if dz<=8 and dist<=10: near.append((dist,k['candidate']))
        if near: c['merged_into']=min(near)[1]
        else: keep.append(c)
    return sorted(keep,key=lambda c:(c['z'],c['candidate']))


def verify_lock():
    stamp=read(LOCK/'lock.json')
    for f,h in stamp['sha256'].items():
        assert digest(BASE/f)==h, f
    return stamp


def freeze():
    if (LOCK/'lock.json').is_file(): return verify_lock()
    LOCK.mkdir(exist_ok=True)
    plan=read(BASE/'admin/plan.json')
    pmap={p['id']:p for p in plan}
    arms=read(BASE/'admin/arm_packets.json')
    assert set(arms)==set(ARMS) and len(plan)==len(pmap)==20
    assert set.union(*(set(ids) for ids in arms.values()))==set(pmap)
    geometry=read(BASE/'admin/mapping.json')[EXPECTED_ALIAS]
    source=geometry['slices']
    assert geometry['case']=='L143' and len(source)==234
    hashes={}
    for name in ('admin/plan.json','admin/arm_packets.json','admin/mapping.json',
                 'admin/render_frozen.json','admin/runner_checksums.json','code/prompt.txt','code/schema.json',
                 'code/run.py','scoring/freeze_score.py','scoring/protocol.txt'):
        f=BASE/name
        if f.is_file():
            hashes[name]=digest(f)
    frozen=read(BASE/'admin/render_frozen.json')
    assert all(digest(BASE/f)==h for f,h in frozen['files_sha256'].items())
    runner_files=read(BASE/'admin/runner_checksums.json')
    assert all(digest(Path(f))==h for f,h in runner_files.items())
    hashes.update({k:v for k,v in frozen['files_sha256'].items()})
    proposals={};threads={};attestations={}
    for p in plan:
        cs,tid,reported=response(p,hashes)
        attestations[p['id']]=reported
        proposals[p['id']]=cs
        assert tid not in threads.values()
        threads[p['id']]=tid
    premerge=[];postmerge=[];coverage=[]
    for arm in ARMS:
        seen=[];pool=[]
        for pid in arms[arm]:
            pkt=pmap[pid];start,stop=pkt['start'],pkt['stop']
            seen.extend(range(start,stop+1))
            coverage.append(dict(arm=arm,packet=pid,start=start,stop=stop,proposals=len(proposals[pid])))
            for n,c in enumerate(proposals[pid],1):
                inst,z_mm,sy,sx=source[c['z']-1]
                id=f"{EXPECTED_ALIAS}_{start:03}_{stop:03}.{n}"
                pool.append(dict(arm=arm,candidate=id,packet=pid,alias=EXPECTED_ALIAS,**c,
                            z_mm=z_mm,instance=inst,sy=sy,sx=sx,merged_into=''))
        assert len(arms[arm])==7 and seen==list(range(1,len(source)+1))
        retained=merge(pool)
        premerge.extend(pool);postmerge.extend(retained)
    for name,data,fields in [('candidates_all.csv',premerge,('arm',*COMMON)),
                             ('candidates.csv',postmerge,('arm',*COMMON)),
                             ('coverage.csv',coverage,('arm','packet','start','stop','proposals'))]:
        path=LOCK/name
        table(path,data,fields)
        hashes[str(path.relative_to(BASE))]=digest(path)
    stamp={'model_requested':'gpt-6.2-astra','frozen_utc':datetime.now(timezone.utc).isoformat(),
           'arms':list(ARMS),'planes_per_arm':len(source),'packets_per_arm':7,'unique_fresh_sessions':len(threads),
           'unique_raw_proposals':sum(len(cs) for cs in proposals.values()),'input_and_output_packet_sessions':threads,
           'separate_event_model_fields_by_packet':attestations,'stderr_model_default_or_fallback_warnings':0,
           'model_identity_basis':'explicit model request in pinned runner, no model-fallback diagnostics; event model fields included when present',
           'render_commit_file':'admin/render_frozen.json','sha256':hashes,'official_reference_opened_for_scoring':False}
    atomic(LOCK/'lock.json',stamp)
    return verify_lock()


def score():
    seal=verify_lock()
    sys.path.insert(0,str(PRIOR/'code'))
    from score import match
    gt=[r for r in rows(PRIOR/'results/reference.csv') if r['case']=='L143']
    assert len(gt)==4 and all(r['alias']==EXPECTED_ALIAS for r in gt)
    c=rows(LOCK/'candidates.csv')
    raw=rows(LOCK/'candidates_all.csv')
    summaries=[];lesions=[];preds=[];strict=[]
    for threshold in LEVELS:
        for arm in ARMS:
            sub=[r for r in c if r['arm']==arm and int(r['confidence'])>=threshold]
            ud={r['candidate']:r for r in sub}
            assert len(ud)==len(sub)
            pairs=match(sub,gt,None);inverse={g:k for k,g in pairs.items()}
            for r in sub:
                preds.append(dict(arm=arm,min_confidence=threshold,**{k:v for k,v in r.items() if k!='arm'},
                           official_match=pairs.get(r['candidate'],''),false_positive=int(r['candidate'] not in pairs)))
            for g in gt:
                id=inverse.get(g['lesion'],'');pred=ud.get(id)
                errxy=math.hypot((float(pred['x'])-float(g['x']))*float(g['sx']),
                                  (float(pred['y'])-float(g['y']))*float(g['sy'])) if pred else None
                errz=abs(float(pred['z_mm'])-float(g['z_mm'])) if pred else None
                lesions.append(dict(arm=arm,min_confidence=threshold,lesion=g['lesion'],diagnosis=g['diagnosis'],
                         reference_instance=g['instance'],key_in_edited_slab=int(128<=int(g['instance'])<=131),
                         detected=int(bool(pred)),candidate=id,predicted_instance=pred['instance'] if pred else '',
                         confidence=pred['confidence'] if pred else '',error_xy_mm=round(errxy,2) if pred else '',
                         error_z_mm=round(errz,2) if pred else ''))
            summaries.append(dict(arm=arm,min_confidence=threshold,slices=seal['planes_per_arm'],
                     all_call_count=sum(r['arm']==arm and int(r['confidence'])>=threshold for r in raw),
                     post_merge_calls=len(sub),refs=len(gt),tp=len(pairs),fp=len(sub)-len(pairs),fn=len(gt)-len(pairs),
                     hit_ids='|'.join(sorted(inverse)),missed_ids='|'.join(sorted({g['lesion'] for g in gt}-set(inverse)))))
            for zlabel,ztol in [('3mm',3.),('10mm',10.)]:
                pairs_z=match(sub,gt,ztol)
                strict.append(dict(arm=arm,min_confidence=threshold,z_rule=zlabel,tp=len(pairs_z),fp=len(sub)-len(pairs_z)))
    for s in summaries:
        raw_ids=next(r['hit_ids'].split('|') for r in summaries if r['arm']=='raw' and r['min_confidence']==s['min_confidence'])
        first=set(filter(None,raw_ids));new=set(filter(None,s['hit_ids'].split('|')))
        s['gained_vs_raw']='|'.join(sorted(new-first));s['lost_vs_raw']='|'.join(sorted(first-new))
        assert s['post_merge_calls']==s['tp']+s['fp'] and s['refs']==s['tp']+s['fn']
    false_alarms=[r for r in preds if r['min_confidence']==1 and r['false_positive']]
    for filename,data,head in [('per_arm.csv',summaries,summaries[0]),
                               ('per_lesion.csv',lesions,lesions[0]),
                               ('candidate_matches.csv',preds,('arm','min_confidence',*COMMON,'official_match','false_positive')),
                               ('unmatched_primary.csv',false_alarms,('arm','min_confidence',*COMMON,'official_match','false_positive')),
                               ('axial_sensitivity.csv',strict,strict[0])]:
        table(SCORING/filename,data,list(head))
    names={'raw':'原始低剂量','routine':'配对常规剂量','quant1':'定量初稿一（最终选用）','quant2':'定量初稿二（最终选用）',
           'fb1':'反馈重试一','fb2':'反馈重试二','repeat1':'无反馈重抽一','repeat2':'无反馈重抽二'}
    straightforward=[]
    for line in summaries:
        hit=set(filter(None,line['hit_ids'].split('|')))
        straightforward.append({'图像版本':names[line['arm']],'最低置信度':line['min_confidence'],
                   '整卷候选数（去重后）':line['post_merge_calls'],'匹配病灶数（共 4 处）':line['tp'],
                   '误报数（未匹配候选）':line['fp'],'检出的病灶':'、'.join(sorted(hit)) or '无',
                   '目标 L143_3':'检出' if 'L143_3' in hit else '漏检','相对原始低剂量新增':line['gained_vs_raw'].replace('|','、') or '无',
                   '相对原始低剂量丢失':line['lost_vs_raw'].replace('|','、') or '无'})
    table(SCORING/'各版本盲读结果.csv',straightforward,list(straightforward[0]))
    outputs=['各版本盲读结果.csv','per_arm.csv','per_lesion.csv','candidate_matches.csv','unmatched_primary.csv','axial_sensitivity.csv']
    atomic(SCORING/'complete.json',dict(lock_sha256=digest(LOCK/'lock.json'),
            score_time_utc=datetime.now(timezone.utc).isoformat(),reference_sha256=digest(PRIOR/'results/reference.csv'),
            matching_implementation=str(PRIOR/'code/score.py'),matching_sha256=digest(PRIOR/'code/score.py'),
            outputs_sha256={p:digest(SCORING/p) for p in outputs}))


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('action',choices=['freeze','score','all'])
    opt=ap.parse_args()
    if opt.action in ('freeze','all'): freeze()
    if opt.action in ('score','all'): score()

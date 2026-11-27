"""Freeze accepted blind reads before reference access; validate the entire imaging coverage."""
from pathlib import Path
from collections import defaultdict
import csv,hashlib,json,math,sys
from datetime import datetime,timezone
R=Path(__file__).resolve().parents[1]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def writecsv(p,rows,cols):
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=cols);w.writeheader();w.writerows(rows)
def main():
    dest=R/'locked'; sig=dest/'lock.json'
    if sig.exists():
        obj=json.loads(sig.read_text())
        for f,h in obj['hashes'].items():
            if sha(R/f)!=h:raise RuntimeError('Lock mismatch '+f)
        print('Verified existing lock',obj['frozen_utc']);return
    plan=json.loads((R/'admin/plan.json').read_text());mapping=json.loads((R/'admin/mapping.json').read_text())
    hashes={};allcs=[];kept=[];coverage=defaultdict(list);packets=[]
    for p in plan:
        file=R/'raw'/(p['id']+'.json')
        if not file.exists():raise RuntimeError('Missing '+p['id'])
        response=json.loads(file.read_text());assert response['model_requested']=='gpt-6.2-astra'
        hashes[str(file.relative_to(R))]=sha(file)
        logfile=R/'raw'/response['event_log'];hashes[str(logfile.relative_to(R))]=sha(logfile)
        events=[json.loads(l) for l in logfile.read_text().splitlines() if l.startswith('{')]
        assert any(e['type']=='turn.completed' for e in events)
        assert all(e['item']['type'] in ('agent_message','reasoning') or (e['item']['type']=='error' and e['item'].get('message','').startswith('Falling back from WebSockets to HTTPS transport.')) for e in events if e.get('item'))
        assert [i['sha256'] for i in p['images']]==response['image_sha256']
        for i in p['images']:assert sha(R/'reader'/i['file'])==i['sha256']
        alias=p['alias']; coverage[alias].extend(range(p['start'],p['stop']+1))
        packets.append(dict(batch=p['id'],alias=alias,first=p['start'],last=p['stop'],candidates=len(response['candidates'])))
        for j,c in enumerate(response['candidates'],1):
            inst,mm,sy,sx=mapping[alias]['slices'][c['z']-1]
            allcs.append(dict(candidate=f"{p['id']}.{j}",alias=alias,**c,z_mm=mm,instance=inst,sy=sy,sx=sx,merged_into=''))
    for alias,a in coverage.items():assert a==list(range(1,len(mapping[alias]['slices'])+1))
    assert sum(map(len,coverage.values()))==2378 and len(coverage)==10
    for c in sorted(allcs,key=lambda c:(-c['confidence'],c['candidate'].split('.')[0],c['z'],int(c['candidate'].split('.')[-1]))):
        matches=[]
        for k in kept:
            if k['alias']!=c['alias']:continue
            dz=abs(k['z_mm']-c['z_mm'])
            dist=math.sqrt(((k['x']-c['x'])*c['sx'])**2+((k['y']-c['y'])*c['sy'])**2+dz**2)
            if dz<=8 and dist<=10:matches.append((dist,k['candidate']))
        if matches:c['merged_into']=min(matches)[1]
        else:kept.append(c)
    cols=['candidate','alias','z','x','y','confidence','observation','z_mm','instance','sy','sx','merged_into']
    writecsv(dest/'candidates_all.csv',allcs,cols)
    writecsv(dest/'candidates.csv',sorted(kept,key=lambda a:(a['alias'],a['z'],a['candidate'])),cols)
    writecsv(dest/'coverage.csv',packets,list(packets[0]))
    for p in [R/'code/prompt.txt',R/'code/schema.json',R/'admin/protocol.txt',R/'admin/plan.json',R/'admin/mapping.json',R/'code/read.py',R/'code/lock.py',dest/'candidates_all.csv',dest/'candidates.csv',dest/'coverage.csv']:
        hashes[str(p.relative_to(R))]=sha(p)
    obj=dict(frozen_utc=datetime.now(timezone.utc).isoformat(),model='gpt-6.2-astra',cases=len(coverage),slices=2378,packets=len(plan),raw=len(allcs),unique=len(kept),hashes=hashes)
    temp=sig.with_suffix('.tmp');temp.write_text(json.dumps(obj,indent=2));temp.replace(sig)
    print('Frozen',obj['frozen_utc'],'raw',len(allcs),'unique',len(kept))
if __name__=='__main__':main()

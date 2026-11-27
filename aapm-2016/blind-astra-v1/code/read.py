"""Fresh, image-only sessions; successful tool-use or incomplete reads invalidate a batch."""
from pathlib import Path
import argparse,concurrent.futures,csv,hashlib,json,os,re,subprocess,time
R=Path(__file__).resolve().parents[1]
def restore(p):
    rid=p['id']
    for log in sorted((R/'raw').glob(rid+'.a*.jsonl')):
        msg=log.with_suffix('.txt')
        try:
            events=[json.loads(l) for l in log.read_text().splitlines() if l.startswith('{')]
            if not any(v['type']=='turn.completed' for v in events):continue
            if any(v['item']['type'] not in ('agent_message','reasoning') and not (v['item']['type']=='error' and v['item'].get('message','').startswith('Falling back from WebSockets to HTTPS transport.')) for v in events if v.get('item')):continue
            obj=json.loads(msg.read_text());cs=obj['candidates'];assert isinstance(cs,list)
            for c in cs:
                assert all(type(c[k])==int for k in ('x','y','z','confidence'))
                assert 0<=c['x']<512 and 0<=c['y']<512 and 1<=c['confidence']<=3 and p['start']<=c['z']<=p['stop']
            obj.update(batch=rid,model_requested='gpt-6.2-astra',event_log=log.name,image_sha256=[im['sha256'] for im in p['images']])
            final=R/'raw'/(rid+'.json')
            if final.is_file() and json.loads(final.read_text()).get('event_log')==log.name:return True
            temp=final.with_suffix('.recovered');temp.write_text(json.dumps(obj,ensure_ascii=False,indent=2));temp.replace(final)
            return True
        except (OSError,ValueError,AssertionError,KeyError):continue
    return False

def read(p):
    rid=p['id']; final=R/'raw'/f'{rid}.json'
    if restore(p):return rid,'existing'
    args=['codex','exec','--ephemeral','--skip-git-repo-check','--ignore-user-config','--ignore-rules','-C','/tmp/aapm-astra-neutral','-s','read-only','-m','gpt-6.2-astra',
        '-c','model_reasoning_effort="medium"','-c','web_search="disabled"','-c','project_doc_max_bytes=0','--disable','apps','--disable','shell_tool','--disable','unified_exec',
        '--json','--output-schema',str(R/'code/schema.json')]
    for im in p['images']:
        file=R/'reader'/im['file']
        assert hashlib.sha256(file.read_bytes()).hexdigest()==im['sha256']
        args+=['-i',str(file)]
    prompt=(R/'code/prompt.txt').read_text()+f"\nRequested slice range Z {p['start']:03} through {p['stop']:03} inclusive."
    # No other workspace-derived or identifying information is passed as prompt content.
    env=os.environ.copy()
    for k in ('CODEX_THREAD_ID','CODEX_THREAD_SOURCE','CODEX_INTERNAL_ORIGINATOR_OVERRIDE'):env.pop(k,None)
    for attempt in range(1,4):
        att=R/'raw'/f'{rid}.a{time.time_ns()}'
        msg=att.with_name(att.name+'.txt')
        with open(str(att)+'.jsonl','w') as o,open(str(att)+'.stderr','w') as e:
            try:
                ret=subprocess.run(args+['-o',str(msg),'-'],cwd='/tmp/aapm-astra-neutral',env=env,input=prompt,text=True,stdout=o,stderr=e,timeout=300)
            except subprocess.TimeoutExpired:
                print(rid,'timeout',flush=True);continue
        try:
            if ret.returncode:raise ValueError('cli exit '+str(ret.returncode))
            events=[json.loads(l) for l in Path(str(att)+'.jsonl').read_text().splitlines() if l.startswith('{')]
            types={v.get('item',{}).get('type') for v in events if v.get('item')}
            forbidden=types-{'agent_message','reasoning',None}
            if forbidden=={'error'} and all(v['item'].get('message','').startswith('Falling back from WebSockets to HTTPS transport.') for v in events if v.get('item',{}).get('type')=='error'):forbidden=set()
            if forbidden:raise ValueError('non-reading events '+str(forbidden))
            if not any(v.get('type')=='turn.completed' for v in events):raise ValueError('no completed turn')
            obj=json.loads(msg.read_text());cs=obj['candidates'];assert isinstance(cs,list)
            for c in cs:
                assert all(type(c[k])==int for k in ('x','y','z','confidence'))
                assert 0<=c['x']<512 and 0<=c['y']<512 and 1<=c['confidence']<=3 and p['start']<=c['z']<=p['stop']
            obj.update(batch=rid,model_requested='gpt-6.2-astra',event_log=att.name+'.jsonl',image_sha256=[im['sha256'] for im in p['images']])
            tmp=final.with_suffix('.tmp');tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2));tmp.replace(final)
            print(rid,'ok',len(cs),flush=True);return rid,'ok'
        except Exception as ex:
            print(rid,'invalid',attempt,str(ex),flush=True)
            if attempt<3:time.sleep(2*attempt)
    return rid,'failed'
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--reverse',action='store_true');ap.add_argument('--one',action='store_true');ap.add_argument('--skip-first',action='store_true');ap.add_argument('--workers',type=int,default=4)
    opts=ap.parse_args()
    path=R/'admin/plan.json'
    if not path.exists():path=R/'admin/plan.partial.json'
    plan=json.loads(path.read_text())
    if opts.reverse:plan=list(reversed(plan))
    if opts.one:plan=plan[:1]
    if opts.skip_first:plan=plan[1:]
    with concurrent.futures.ThreadPoolExecutor(opts.workers) as ex:res=list(ex.map(read,plan))
    if any(s=='failed' for _,s in res):raise SystemExit(1)

"""Retrieve the official release assets directly in verified HTTP byte ranges."""
from concurrent.futures import ThreadPoolExecutor
import hashlib, json, os, pathlib, random, threading, time, zipfile
import requests
root=pathlib.Path(__file__).resolve().parents[1] / 'weights'
def session():
    s=requests.Session()
    s.trust_env=False
    return s
def release(tag):
    r=session().get('https://api.github.com/repos/wasserth/TotalSegmentator/releases/tags/'+tag, timeout=25)
    r.raise_for_status()
    return r.json()['assets']
def download(item):
    out=root/item['name']
    url=item['url']+'?v='+str(time.time_ns())
    r=session().get(url,headers={'Accept':'application/octet-stream'},allow_redirects=False,timeout=25)
    r.raise_for_status()
    url=r.headers['Location']
    size=item['size']
    chunk=2**20
    folder=root/(out.name+'.parts')
    folder.mkdir(exist_ok=True)
    def part(i):
        f=folder/str(i)
        a=i*chunk
        b=min(size,(i+1)*chunk)-1
        if f.exists() and f.stat().st_size==b-a+1:return
        for retry in range(6):
            try:
                resp=session().get(url,headers={'Range':f'bytes={a}-{b}'},timeout=(10,40))
                assert resp.status_code==206 and resp.headers['Content-Range'].startswith(f'bytes {a}-{b}/') and len(resp.content)==b-a+1
                f.write_bytes(resp.content)
                return
            except Exception:
                if retry==5:raise
                time.sleep(1+random.random())
    count=(size+chunk-1)//chunk
    with ThreadPoolExecutor(16) as pool:list(pool.map(part,range(count)))
    h=hashlib.sha256()
    with out.open('wb') as fd:
        for i in range(count):
            buf=(folder/str(i)).read_bytes();fd.write(buf);h.update(buf)
    if item.get('digest'):assert 'sha256:'+h.hexdigest()==item['digest']
    with zipfile.ZipFile(out) as z:z.extractall(root/'models')
    print(out.name,h.hexdigest(),flush=True)
    for f in folder.iterdir():f.unlink()
    folder.rmdir()
assets=[]
for tag,prefix in [('v2.0.0-weights',('Dataset298_','Dataset297_')),('v2.4.0-weights',('Dataset008_',)),('v2.5.0-weights',('Dataset591_',))]:
    assets.extend(a for a in release(tag) if a['name'].startswith(prefix))
(root/'release-assets.json').write_text(json.dumps([{k:a.get(k) for k in ('name','size','digest','url','browser_download_url')} for a in assets],indent=2))
with ThreadPoolExecutor(4) as pool:list(pool.map(download,assets))

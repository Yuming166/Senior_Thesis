from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import hashlib, requests, time, os
root=Path(__file__).resolve().parents[1]/'weights'
repo='ljwztc/CLIP-Driven-Universal-Model'
filename='clip_driven_universal_swin_unetr.pth'
def session():
    s=requests.Session();s.trust_env=False;return s
s=session()
details=s.get(f'https://hf-mirror.com/api/models/{repo}/tree/main?recursive=false&expand=true',timeout=15).json()
entry=next(x for x in details if x['path']==filename)
size=entry['size']; sha=entry['lfs']['oid']
url=s.get(f'https://hf-mirror.com/{repo}/resolve/main/{filename}?download=true&t={time.time_ns()}',allow_redirects=False,timeout=18).headers['location']
parts=root/'universal.parts';parts.mkdir(exist_ok=True)
step=2**21
def download(i):
    a=i*step;b=min(a+step,size)-1;p=parts/str(i)
    if p.exists() and p.stat().st_size==b-a+1:return
    for retry in range(5):
        try:
            resp=session().get(url,headers={'Range':f'bytes={a}-{b}'},timeout=(12,60))
            assert resp.status_code==206 and len(resp.content)==b-a+1 and resp.headers['Content-Range'].startswith(f'bytes {a}-{b}/')
            p.write_bytes(resp.content);return
        except Exception:
            if retry==4:raise RuntimeError(f'failed to fetch byte range {i}') from None
            time.sleep(1)
count=(size+step-1)//step
with ThreadPoolExecutor(20) as pool:list(pool.map(download,range(count)))
h=hashlib.sha256()
with (root/filename).open('wb') as f:
    for i in range(count):
        buf=(parts/str(i)).read_bytes();f.write(buf);h.update(buf)
assert h.hexdigest()==sha
print(filename,h.hexdigest())
for p in parts.iterdir():p.unlink()
parts.rmdir()

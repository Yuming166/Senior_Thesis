"""Fetch the official AAPM image-domain cohort (3 mm B30) directly, with chunk resume."""
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import re
import shutil
import time
from urllib.parse import urlparse
import zipfile

import requests

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "archives"
SHARE = "eaw4jddb53keg1bptavvvd1sf4x3pe9h"
ENTRY = "https://www.box.com/index.php"
FILES = {
    "train-quarter.zip": "856961526983",
    "train-full.zip": "856956352254",
    "test-quarter.zip": "854042350026",
    "train-labels.zip": "857880974115",
    "test-labels.zip": "857880339534",
}
BLOCK = 8 * 1024**2

def direct_session():
    s = requests.Session()
    s.trust_env = False
    s.headers["Accept-Encoding"] = "identity"
    return s

def locate(file_id):
    with direct_session() as session:
        params = dict(rm="box_download_shared_file", shared_name=SHARE, file_id="f_" + file_id)
        with session.get(ENTRY, params=params, headers={"Range": "bytes=0-0"}, timeout=(12,35), stream=True) as r:
            r.raise_for_status()
            if r.status_code != 206 or urlparse(r.url).hostname != "public.boxcloud.com":
                raise RuntimeError("Unexpected source or missing range support")
            match = re.fullmatch(r"bytes 0-0/(\d+)", r.headers["Content-Range"])
            return r.url, int(match[1])

def block_job(item):
    file_id, url, size, start, dest = item
    stop = min(size, start + BLOCK) - 1
    target = dest / str(start)
    if target.exists() and target.stat().st_size == stop-start+1:
        return 0
    temp = target.with_suffix(".tmp")
    for attempt in range(9):
        try:
            done = temp.stat().st_size if temp.exists() else 0
            if done == stop-start+1:
                temp.replace(target)
                return done
            if done > stop-start+1:
                raise IOError("Unexpected partial file length")
            offset = start + done
            with direct_session() as session, session.get(url, headers={"Range": f"bytes={offset}-{stop}"}, stream=True, timeout=(12,40)) as r:
                if r.status_code != 206 or r.headers.get("Content-Range") != f"bytes {offset}-{stop}/{size}":
                    raise RuntimeError(f"Unexpected HTTP {r.status_code} or range")
                with temp.open("ab") as f:
                    for data in r.iter_content(512*1024):
                        f.write(data)
            if temp.stat().st_size != stop-start+1:
                raise IOError("Incomplete chunk")
            temp.replace(target)
            return stop-start+1
        except (OSError, RuntimeError, requests.RequestException) as exc:
            print(dest.name,start,"retry",attempt+1,type(exc).__name__,flush=True)
            if attempt==8: raise RuntimeError(f"Direct download failed at {dest.name} {start}") from None
            time.sleep(min(2**attempt,10))
            if attempt in (2,5): url,_=locate(file_id)

def main():
    DEST.mkdir(exist_ok=True)
    manifest=[]
    def prepare(kv):
        name,file_id=kv
        for i in range(5):
            try:
                url,size=locate(file_id)
                break
            except Exception:
                if i==4: raise RuntimeError("Could not obtain official direct link: "+name) from None
                time.sleep(2)
        return name,file_id,url,size
    with ThreadPoolExecutor(5) as pool:
        sources=list(pool.map(prepare,FILES.items()))
    jobs=[]
    for name,file_id,url,size in sources:
        path=DEST/name
        folder=DEST/(name+".chunks")
        folder.mkdir(exist_ok=True)
        print(name,size,flush=True)
        if not (path.exists() and path.stat().st_size==size):
            jobs.extend((file_id,url,size,start,folder) for start in range(0,size,BLOCK))
    # Fetch annotations first, then train, then holdout; keep signed links in memory only.
    jobs.sort(key=lambda j: (0 if 'labels' in j[-1].name else 1 if 'train' in j[-1].name else 2,j[3]))
    with ThreadPoolExecutor(36) as pool:
        for n,f in enumerate(as_completed([pool.submit(block_job,j) for j in jobs]),1):
            f.result()
            if n%30==0: print("chunks",n,"/",len(jobs),flush=True)
    for name,file_id,url,size in sources:
        path=DEST/name
        folder=DEST/(name+".chunks")
        if not (path.exists() and path.stat().st_size==size):
            temp=path.with_suffix(".assembling")
            with temp.open("wb") as out:
                for start in range(0,size,BLOCK):
                    with (folder/str(start)).open("rb") as f:shutil.copyfileobj(f,out)
            assert temp.stat().st_size==size
            temp.replace(path)
        with zipfile.ZipFile(path) as z:
            bad=z.testzip()
            if bad:raise IOError(f"CRC failed: {name} {bad}")
            count=sum(not x.is_dir() for x in z.infolist())
        with path.open("rb") as f: sha=hashlib.file_digest(f,"sha256").hexdigest()
        manifest.append(dict(archive=name,box_file_id=file_id,bytes=size,sha256=sha,entries=count,zip_crc="pass",source_host="public.boxcloud.com",proxy=False))
        print("verified",name,count,flush=True)
        for block in folder.iterdir():
            if block.name.isdigit():block.unlink()
        if not any(folder.iterdir()):folder.rmdir()
    (DEST/"manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
if __name__=="__main__":main()

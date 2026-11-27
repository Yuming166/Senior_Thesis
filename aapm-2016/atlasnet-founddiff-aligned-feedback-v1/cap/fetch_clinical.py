"""Fetch only the public TCIA abdomen member via a temporary authenticated route."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
import os
import re
import secrets
import socket
import struct
import subprocess
import tempfile
import time
import zipfile
import zlib

import requests
import yaml

ROOT=Path(__file__).resolve().parents[1]
URL=json.loads((ROOT/"admin/TCIA官方来源.json").read_text())["official_clinical_download"]


class RemoteArchive(io.RawIOBase):
    def __init__(self,session,size):
        self.session=session
        self.size=size
        self.pos=0
        self.transferred=0

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self,offset,whence=0):
        start=(0,self.pos,self.size)[whence]
        self.pos=start+offset
        return self.pos

    def read(self,n=-1):
        stop=self.size if n<0 else min(self.size,self.pos+n)
        if stop<=self.pos:
            return b""
        bounds=f"bytes={self.pos}-{stop-1}"
        for _ in range(3):
            try:
                with self.session.get(URL,headers={"Range":bounds},timeout=(8,24)) as response:
                    response.raise_for_status()
                    chunk=response.content
                    if response.status_code==206 and len(chunk)==stop-self.pos:
                        self.pos=stop
                        self.transferred+=len(chunk)
                        return chunk
            except requests.RequestException:
                pass
        raise OSError(f"server did not return {bounds}")


def start():
    target=ROOT/"inputs/TCIA_Abdomen_Clinical_v4_20260721.zip"
    record=ROOT/"admin/TCIA腹部子包下载核验.json"
    if target.is_file() and record.is_file():
        with target.open("rb") as f:
            assert hashlib.file_digest(f,"sha256").hexdigest()==json.loads(record.read_text())["sha256"]
        print(target,"already verified",flush=True)
        return
    original=yaml.safe_load((Path.home()/".config/mihomo/config.yaml").read_text())
    pool=[p for p in original["proxies"] if re.search(r"日本|Japan|🇯🇵|\bJP\b",p["name"],re.I)]
    node=pool[len(pool)//2]
    with tempfile.TemporaryDirectory(prefix="tcia-probe-") as tmp:
        with socket.socket() as sock:
            sock.bind(("127.0.0.1",0))
            port=sock.getsockname()[1]
        auth=secrets.token_hex(20)
        settings={"mode":"rule","allow-lan":False,"bind-address":"127.0.0.1","mixed-port":port,"ipv6":False,
                  "log-level":"silent","authentication":[f"study:{auth}"],
                  "proxies":[dict(node,name="TCIA")],"rules":["MATCH,TCIA"]}
        config=Path(tmp)/"config.yaml"
        with os.fdopen(os.open(config,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600),"w") as f:
            yaml.safe_dump(settings,f)
        process=subprocess.Popen([str(Path.home()/".local/bin/mihomo"),"-d",tmp,"-f",str(config)],
                                 stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
        try:
            time.sleep(.6)
            with requests.Session() as s:
                s.trust_env=False
                s.proxies={"https":f"http://study:{auth}@127.0.0.1:{port}"}
                with s.get(URL,headers={"Range":"bytes=0-127"},timeout=(8,15)) as first:
                    assert first.status_code==206 and first.content.startswith(b"PK")
                    size=int(first.headers["Content-Range"].rsplit("/",1)[1])
                remote=RemoteArchive(s,size)
                with zipfile.ZipFile(remote) as archive:
                    files=archive.infolist()
                    print([(item.filename,item.file_size,item.compress_size) for item in files],flush=True)
                    candidates=[item for item in files if "abdomen" in Path(item.filename).name.lower()
                                and Path(item.filename).suffix.lower()==".zip"]
                    assert len(candidates)==1,[(f.filename,f.file_size) for f in files]
                    member=candidates[0]
                    temporary=target.with_suffix(".partial")
                    assert member.compress_type==zipfile.ZIP_STORED
                    remote.seek(member.header_offset)
                    header=remote.read(30)
                    assert header[:4]==b"PK\x03\x04"
                    name_bytes,extra_bytes=struct.unpack_from("<HH",header,26)
                    start=member.header_offset+30+name_bytes+extra_bytes
                    arrived=temporary.stat().st_size if temporary.is_file() else 0
                    assert 0<=arrived<=member.file_size
                    batch=[(start+offset,min(4<<20,member.file_size-offset))
                           for offset in range(arrived,member.file_size,4<<20)]
                    def fetch(offset_and_size):
                        offset,length=offset_and_size
                        with requests.Session() as separate:
                            separate.trust_env=False
                            separate.proxies.update(s.proxies)
                            span=RemoteArchive(separate,size)
                            span.seek(offset)
                            return span.read(length)
                    with ThreadPoolExecutor(max_workers=6) as pool,temporary.open("ab",buffering=0) as out:
                        for data in pool.map(fetch,batch):
                            out.write(data)
                            remote.transferred+=len(data)
                            print("abdominal bytes present",out.tell(),"/",member.file_size,flush=True)
                    crc=0
                    with temporary.open("rb") as f:
                        while chunk:=f.read(4<<20):
                            crc=zlib.crc32(chunk,crc)
                    assert crc==member.CRC
                    with zipfile.ZipFile(temporary) as sub:
                        assert sub.testzip() is None
                        xlsx=[x for x in sub.namelist() if Path(x).suffix.lower()==".xlsx"]
                        imgs=[x for x in sub.namelist() if Path(x).suffix.lower() in (".jpg",".jpeg",".png")]
                        print("workbooks",xlsx,"snapshots",len(imgs),flush=True)
                        assert len(xlsx)==1 and imgs
                    temporary.replace(target)
                    with target.open("rb") as f:
                        content_hash=hashlib.file_digest(f,"sha256").hexdigest()
                    provenance={"source":URL,"parent_zip_bytes":size,"source_member":member.filename,
                                "source_crc32":f"{member.CRC:08x}","member_bytes":target.stat().st_size,
                                "sha256":content_hash,"https_transfer_bytes_this_run":remote.transferred+128,
                                "resumed_bytes":arrived,
                                "clinical_workbooks":xlsx,"screenshot_count":len(imgs)}
                    record.write_text(json.dumps(provenance,indent=2,ensure_ascii=False)+"\n")
                    print(provenance,flush=True)
        finally:
            process.terminate()
            process.wait(timeout=4)


if __name__=="__main__":
    start()

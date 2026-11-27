"""Fetch only the published inference (EMA) tensors, verifying Drive ranges and ZIP CRCs."""
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from hashlib import file_digest
from pathlib import Path
import io
import json
import os
import pickle
import time
from zipfile import ZipFile

import requests
import torch

ROOT = Path(__file__).resolve().parent
WEIGHTS = ROOT.parent / "models/FoundDiff"
MODEL_BYTES = 2091301356
FILE_ID = "1DbTQ9CBA2zka13d0i6YhiaiokBiCk8kJ"
URL = "https://drive.usercontent.google.com/download"
DTYPES = {"FloatStorage": torch.float32, "HalfStorage": torch.float16, "LongStorage": torch.int64}


class Remote(io.RawIOBase):
    def __init__(self, direct):
        self.position = 0
        self.direct = direct
        self.tail = self.fetch(MODEL_BYTES - 524288, MODEL_BYTES)

    def fetch(self, start, stop):
        query = {"id": FILE_ID, "export": "download", "authuser": 0,
                 "confirm": "t", "fd_range": f"{start}-{stop - 1}"}
        header = {"Range": f"bytes={start}-{stop - 1}"}
        expected = f"bytes {start}-{stop - 1}/{MODEL_BYTES}"
        for attempt in range(3):
            try:
                with requests.Session() as session:
                    session.trust_env = not self.direct
                    with session.get(URL, params=query, headers=header, stream=True, timeout=(8, 35)) as resp:
                        if resp.status_code != 206 or resp.headers.get("content-range") != expected:
                            raise OSError(f"Unexpected range response {resp.status_code} for {expected}")
                        body = resp.content
                        if len(body) != stop - start:
                            raise OSError(f"Incomplete range {expected}")
                        return body
            except (OSError, requests.RequestException):
                if attempt == 2:
                    raise
                time.sleep(1 + attempt)

    def seek(self, offset, whence=0):
        self.position = {0: 0, 1: self.position, 2: MODEL_BYTES}[whence] + offset
        return self.position

    def tell(self):
        return self.position

    def read(self, count=-1):
        start = self.position
        stop = MODEL_BYTES if count == -1 else min(MODEL_BYTES, start + count)
        self.position = stop
        if start >= stop:
            return b""
        tail_start = MODEL_BYTES - len(self.tail)
        if start >= tail_start:
            return self.tail[start - tail_start:stop - tail_start]
        return self.fetch(start, stop)


class Metadata(pickle.Unpickler):
    """Read tensor descriptors without importing pickle globals or running model code."""

    def persistent_load(self, item):
        kind, dtype, key, _, size = item
        assert kind == "storage"
        return dtype, key, size

    def find_class(self, module, name):
        if (module, name) == ("collections", "OrderedDict"):
            return OrderedDict
        if module == "torch" and name.endswith("Storage"):
            return name
        if module == "torch._utils" and name in ("_rebuild_tensor", "_rebuild_tensor_v2"):
            return lambda storage, offset, shape, stride, *_: (storage, offset, shape, stride)
        if module == "torch._utils" and name == "_rebuild_parameter":
            return lambda tensor, *_: tensor
        raise ValueError(f"Unexpected checkpoint metadata type {module}.{name}")


def sha(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def main():
    direct = os.environ.get("FOUNDDIFF_DIRECT", "0") == "1"
    source = Remote(direct)
    with ZipFile(source) as remote:
        pickle_name = next(name for name in remote.namelist() if name.endswith("/data.pkl"))
        prefix = pickle_name.removesuffix("data.pkl") + "data/"
        descriptor = Metadata(io.BytesIO(remote.read(pickle_name))).load()
        state = {name.removeprefix("ema_model."): spec for name, spec in descriptor["ema"].items()
                 if name.startswith("ema_model.")}
        selected = {prefix + spec[0][1] for spec in state.values()}
        assert len(state) == 1284 and len(selected) == 1279
        assert any(".dose_encoder." in name for name in state)
        records = sorted(remote.infolist(), key=lambda info: info.header_offset)
        ranges = []
        for here, following in zip(records, records[1:]):
            if here.filename not in selected:
                continue
            start, stop = here.header_offset, following.header_offset
            if ranges and start - ranges[-1][1] <= 192 * 1024:
                ranges[-1][1] = stop
            else:
                ranges.append([start, stop])
        block = 16 * 1024**2
        parts = [(pos, min(pos + block, stop)) for start, stop in ranges
                 for pos in range(start, stop, block)]
        part_dir = WEIGHTS / "ema_download_parts"
        part_dir.mkdir(exist_ok=True)
        sparse = WEIGHTS / "model-400.partial-archive"
        fd = os.open(sparse, os.O_CREAT | os.O_RDWR | os.O_TRUNC, 0o600)
        try:
            os.ftruncate(fd, MODEL_BYTES)
            os.pwrite(fd, source.tail, MODEL_BYTES - len(source.tail))

            def transfer(bounds):
                start, stop = bounds
                path = part_dir / f"{start}-{stop}.bin"
                if not path.exists() or path.stat().st_size != stop - start:
                    incoming = path.with_suffix(".part")
                    incoming.write_bytes(source.fetch(start, stop))
                    incoming.replace(path)
                    downloaded = stop - start
                else:
                    downloaded = 0
                data = path.read_bytes()
                assert os.pwrite(fd, data, start) == len(data)
                return downloaded

            print(f"Fetching only EMA from public checkpoint, {sum(b-a for a,b in parts):,} bytes",
                  "direct" if direct else "through configured proxy", flush=True)
            downloaded_bytes = 0
            with ThreadPoolExecutor(max_workers=4) as pool:
                for index, size in enumerate(pool.map(transfer, parts), 1):
                    downloaded_bytes += size
                    if index % 8 == 0 or index == len(parts):
                        print(f"Verified ranges {index}/{len(parts)} ({downloaded_bytes:,} bytes this run)", flush=True)
        finally:
            os.close(fd)

    tensors = {}
    storages = {}
    with ZipFile(sparse) as partial:
        for name, (storage, offset, shape, stride) in state.items():
            dtype, key, count = storage
            if key not in storages:
                data = bytearray(partial.read(prefix + key))
                num_bytes = torch.empty((), dtype=DTYPES[dtype]).element_size() * count
                assert len(data) == num_bytes
                storages[key] = torch.frombuffer(data, dtype=DTYPES[dtype])
            tensors[name] = torch.as_strided(storages[key], shape, stride, offset)
    final = WEIGHTS / "model-400.ema.pt"
    interim = final.with_suffix(".pt.part")
    torch.save(tensors, interim)
    interim.replace(final)
    receipt = {"official_file_id": FILE_ID, "official_file_bytes": MODEL_BYTES,
               "checkpoint_step": descriptor["step"], "selected_tensors": len(tensors),
               "selected_storage_bytes": sum(t.untyped_storage().nbytes() for t in storages.values()),
               "range_payload_bytes": sum(b - a for a, b in parts),
               "this_run_range_payload_bytes": downloaded_bytes, "download_via_proxy": not direct,
               "all_member_crc_verified": True, "ema_state_sha256": sha(final)}
    (WEIGHTS / "model-400.ema.provenance.json").write_text(json.dumps(receipt, indent=2) + "\n")
    sparse.unlink()
    for cached in part_dir.glob("*.bin"):
        cached.unlink()
    print(receipt, flush=True)


if __name__ == "__main__":
    main()

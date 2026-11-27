"""Dispatch a distinct ephemeral image-only Astra read per unique packet using the legacy verified runner."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
from importlib.util import spec_from_file_location, module_from_spec
import json
from pathlib import Path
import random
import time

ROOT = Path(__file__).resolve().parents[1]
LEGACY = ROOT.parent/'blind-astra-v1/code/read.py'

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--workers',type=int,default=5)
    args=ap.parse_args()
    config=ROOT/'admin/plan.json'
    for _ in range(400):
        if config.is_file():
            break
        time.sleep(2)
    plan=json.loads(config.read_text())
    links=json.loads((ROOT/'admin/arm_packets.json').read_text())
    assert len(plan)==20 and len(links)==8
    assert len({p['id'] for p in plan})==20
    assert {p['id'] for p in plan}=={i for ids in links.values() for i in ids}
    assert all(len(ids)==7 for ids in links.values())
    spec=spec_from_file_location('legacy_isolated_read',LEGACY)
    old=module_from_spec(spec)
    spec.loader.exec_module(old)
    old.R=ROOT
    (ROOT/'admin/runner_checksums.json').write_text(json.dumps({
        str(p):hashlib.sha256(p.read_bytes()).hexdigest()
        for p in [LEGACY,Path(__file__),config,ROOT/'admin/arm_packets.json',ROOT/'code/prompt.txt',ROOT/'code/schema.json']
    },indent=2))
    random.Random(20261121).shuffle(plan)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        results=list(pool.map(old.read,plan))
    if any(status=='failed' for _,status in results):
        raise SystemExit('Some image readings did not complete. See read.log and raw event files.')
    print(f'Validated {len(results)} completed packets',flush=True)

if __name__=='__main__':
    main()

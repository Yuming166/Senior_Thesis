"""Reuse the previous ephemeral image-only Astra runner."""
from concurrent.futures import ThreadPoolExecutor
from importlib.util import spec_from_file_location, module_from_spec
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parent
old=ROOT.parent/"blind-astra-v1/code/read.py"
spec=spec_from_file_location("original_isolated_astra",old)
reader=module_from_spec(spec)
spec.loader.exec_module(reader)
reader.R=ROOT
plan=json.loads((ROOT/"admin/plan.json").read_text())
with ThreadPoolExecutor(max_workers=4) as pool:
    status=list(pool.map(reader.read,plan))
if any(out=="failed" for _,out in status):
    raise SystemExit(1)

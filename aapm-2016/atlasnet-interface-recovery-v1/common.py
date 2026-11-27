"""Shared prior archive and fixed conditions."""
from pathlib import Path
import csv
from hashlib import file_digest
import json

ROOT=Path(__file__).resolve().parent
BASE=ROOT.parent
GPT=BASE/"astra-gptimage-four-blind-v1"
LEGACY=BASE/"astra-gptimage-paired-pilot-v1"
SLABS=BASE/"atlasnet-slab-reference-five-v1"
RUNS=ROOT/"runs"
RES=ROOT/"results"
THRESHOLD=0.5754687786102295
ARMS={"interface":("low_raster","routine_raster"),"recovery":("mean_hu","diff_hu")}


def read(path):
    return json.loads(path.read_text())


def digest(path):
    with path.open("rb") as f:
        return file_digest(f,"sha256").hexdigest()


def table(path):
    with path.open(encoding="utf-8-sig",newline="") as f:return list(csv.DictReader(f))


def dump(path, value):
    t=path.with_suffix(".part")
    t.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+"\n")
    t.replace(path)


def save(path,rows):
    t=path.with_suffix(".part")
    with t.open("w",encoding="utf-8-sig",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=rows[0],lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    t.replace(path)

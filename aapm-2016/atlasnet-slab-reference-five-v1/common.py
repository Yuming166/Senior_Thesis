"""Fixed paths and provenance for the five target-wise experiments."""
import csv
from hashlib import file_digest
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BASE = ROOT.parent
RUNS = ROOT / "runs"
RAW_ATLAS = BASE / "atlasnet-ld-blind-v1"
ROUTINE_ATLAS = BASE / "atlasnet-full-dose-v1"
LOW_CT = BASE / "detectors-v1/ct"
ROUTINE_CT = BASE / "detectors-full-v1/ct"
REFERENCE = BASE / "blind-astra-v1/results/reference.csv"
PREVIOUS = BASE / "astra-gptimage-slab-reference-v1"
OPPORTUNITIES = PREVIOUS / "results/十例开发集机会病灶.csv"
TARGETS = ("L192_3", "L291_3", "L291_4", "L291_5", "L506_2")
OFFSETS = (-2, -1, 0, 1)
THRESHOLD = 0.5754687786102295


def digest(path):
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def load_json(path):
    return json.loads(path.read_text())


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def save_json(path, data):
    tmp = path.with_suffix(".part")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def save_csv(path, rows, columns=None):
    tmp = path.with_suffix(".part")
    with tmp.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns or list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)

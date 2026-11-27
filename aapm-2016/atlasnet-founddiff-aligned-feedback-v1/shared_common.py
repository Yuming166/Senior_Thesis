"""Frozen cohorts, paths and initialization for the shared L229 experiment."""
import csv
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parent
BASE=ROOT.parent
OUT=ROOT/"shared"
TCIA=ROOT/"tcia"
OLD=BASE/"atlasnet-founddiff-observer-audit-v1"/"data-expansion"
MODEL=BASE/"models/AtlasNet-Tumors/nnUnet_resencM_trained_lesion_3_organs"
LOCK=BASE/"atlasnet-ld-blind-v1"
CASES=("L229",)
STEPS=300
WARMUP=10
CHECKPOINTS=(0,25,100,300)
SEED=221121
THRESHOLD=0.5754687786102295
WIDE=50
ARMS=("fidelity","response","features")


def read(path):
    return json.loads(path.read_text())


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def save(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+".part")
    temp.write_text(json.dumps(data,indent=2,ensure_ascii=False)+"\n")
    temp.replace(path)


def csv_rows(path):
    with path.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def write_rows(path,rows):
    if not rows:
        return
    with path.open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def cohorts():
    a=read(TCIA/"admin/患者划分冻结.json")["assignment"]
    return {g:tuple(sorted(c for c,m in a.items() if m["split"]==g))
            for g in ("train","validation","test")}


def locate(case):
    for p in (TCIA/"data/pilot"/case, OLD/"pilot"/case,OUT/"data/pilot"/case):
        if (p/"pair_verified.json").is_file():
            return p
    raise FileNotFoundError(case)


def protocol():
    groups=cohorts()
    cards=TCIA/"admin/真实转移灶恢复训练样本.json"
    assert {c["lesion"] for c in read(cards)}=={"L229_1","L229_3"}
    config=dict(version=1,train_sites=["L229_1","L229_3"],train_patient="L229",
      clinical_validation=groups["validation"],locked_test=groups["test"],targets_sha256=sha(cards),seed=SEED,
      optimizer="AdamW, lr=5e-4, wd=1e-4, constant after common 10 paired-fidelity updates",
      update_limit=STEPS,checkpoint_updates=CHECKPOINTS,
      site_schedule="alternate sites every update. For feedback, once every 8 updates, switching sites each block",
      task_input="real original sign-correct HU and low-dose-derived FoundDiff on five native adjacent planes",
      response="one-sided beta-1 SmoothL1 toward matched joint-reference native pooled logit; weight 0.002",
      features="normalized final decoder activations with identical native window, mirroring and edit scope; weight 0.08",
      all_arms_use_joint_edit_image_for_feedback=True,
      fixed_top5_threshold=THRESHOLD,wide_budget=WIDE,wide_thresholds="all harmonized breakpoints; descriptive, validation only",
      expected_validation_metastases=10,no_row_not_negative=True,
      structure_budget_arms="error-constraint pilot; explicit margins relative to equally updated fidelity; train only")
    p=OUT/"admin/方案冻结.json"
    if p.exists():
        assert read(p)==json.loads(json.dumps(config))
    else:
        save(p,config)
    return config

"""Reproduce the locked patient-held-out linear heads with one fresh process per fold.

From this directory run ../../detectors-v1/.venv/bin/python -B train.py.
Temporary patient shards isolate prototype/reference inputs at the fit boundary.
"""
from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import warnings
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

# Explicit thread budgets also apply to the separate fitting processes.
for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"
sys.dont_write_bytecode = True

import numpy as np
import scipy
import sklearn
from scipy.special import expit
from sklearn.decomposition import PCA
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
DATA = STUDY.parent
PRIMARY = DATA / "atlasnet-ld-blind-v1/candidates/primary.csv"
REFERENCE = DATA / "blind-astra-v1/results/reference.csv"
SCORER = DATA / "blind-astra-v1/code/score.py"
PINNED = {
    HERE / "protocol.json": "38ad19312673d55e47b31296ab8f1ed58bf69a946a39240889d02bd754a35ec7",
    HERE / "amendment.json": "be5cab36ff8346dd40790855274fe34a26229e2914ec79b161d16c23e23d53d0",
    PRIMARY: "5eeea688347b2cffa414c475823fa723f7adaafb775a87676876575356fa01f0",
    REFERENCE: "7188289510b35d2758534ce1bf7b8bee214569052cb520c559146a2e9c0e2e14",
    SCORER: "70374314bb1e25a551902f259bb914927aae9802b586623f46db3e0278fde2c5",
    SCORER.with_name("lock.py"): "eafa1e525ab7a70d06ebdfd7b67c51cbf67b2bb95dbb6e78a608cdfef8976f79",
}
OOF_COLUMNS = ["pid", "candidate_id", "x", "y", "z", "baseline_score", "head_score",
               "baseline_cal_call", "head_cal_call"]


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def checked_hash(path, expected):
    digest = sha(path)
    if digest != expected:
        raise ValueError(f"Hash mismatch for {path}")
    return digest


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows, columns):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def freeze_inputs():
    hashes = {str(p): checked_hash(p, h) for p, h in PINNED.items()}
    for directory in (STUDY / "features", STUDY / "training_sites"):
        marker = directory / "frozen.json"
        expected = json.loads(marker.read_bytes())["embeddings_sha256"]
        source = directory / "embeddings.npz"
        hashes[str(source)] = checked_hash(source, expected)
        hashes[str(marker)] = sha(marker)
    marker = PRIMARY.with_name("frozen.json")
    source = json.loads(marker.read_bytes())
    assert source["files"]["primary.csv"] == hashes[str(PRIMARY)]
    assert source["primary_k"] == 5 and source["primary_rows"] == 50
    hashes[str(marker)] = sha(marker)
    hashes[str(Path(__file__).resolve())] = sha(Path(__file__).resolve())
    return hashes, sorted(source["cohort"])


def read_embedding_input(directory, id_key):
    with np.load(STUDY / directory / "embeddings.npz", allow_pickle=False) as arrays:
        ids = arrays[id_key].astype(str)
        values = np.asarray(arrays["X"])
        assert ids.ndim == 1 and values.ndim == 2 and len(ids) == len(values)
        assert len(ids) == len(set(ids)) and values.shape[1] > 0
        assert np.issubdtype(values.dtype, np.floating) and np.isfinite(values).all()
        pids = arrays["pids"].astype(str) if directory == "training_sites" else None
        if pids is not None:
            assert pids.shape == ids.shape
    return ids, values, pids


def partition(work, cases):
    """Administrative split only. No estimator, threshold, or performance measurement."""
    assert len(cases) == len(set(cases)) == 10
    candidates = read_csv(PRIMARY)
    assert Counter(c["pid"] for c in candidates) == {pid: 5 for pid in cases}
    assert len({c["candidate_id"] for c in candidates}) == 50
    assert all(np.isfinite([float(c[k]) for k in ("x", "y", "z", "score", "slice_z_mm")]).all()
               for c in candidates)
    cid, cv, _ = read_embedding_input("features", "candidate_ids")
    indices = {key: i for i, key in enumerate(cid)}
    assert set(indices) == {c["candidate_id"] for c in candidates}
    lid, lv, lpid = read_embedding_input("training_sites", "site_ids")
    assert cv.shape[1] == lv.shape[1] and set(lpid) <= set(cases)

    # Make separate patient files for the entire candidate table and for the protected
    # training references/lesion-centered vectors. A fold never opens its held-out
    # patient's reference/site file. Negative-reference cases retain empty site files.
    references = read_csv(REFERENCE)
    assert len(references) == len({g["lesion"] for g in references}) == 31
    assert set(g["case"] for g in references) <= set(cases)
    for pid in cases:
        rows = [c for c in candidates if c["pid"] == pid]
        assert sorted(int(c["rank"]) for c in rows) == list(range(1, 6))
        candidate_ids = [c["candidate_id"] for c in rows]
        np.savez(work / f"{pid}-candidates.npz",
                 candidate_ids=np.array(candidate_ids), X=cv[[indices[k] for k in candidate_ids]])
        write_json(work / f"{pid}-candidates.json", rows)
        refs = [dict(g, alias=pid) for g in references if g["case"] == pid]
        local = lpid == pid
        assert {g["lesion"] for g in refs} == set(lid[local])
        write_json(work / f"{pid}-trainrefs.json", refs)
        np.savez(work / f"{pid}-trainsites.npz", site_ids=lid[local], X=lv[local])


def load_candidates(work, cases):
    rows, values = [], []
    for pid in cases:
        local = json.loads((work / f"{pid}-candidates.json").read_bytes())
        with np.load(work / f"{pid}-candidates.npz", allow_pickle=False) as arrays:
            assert [r["candidate_id"] for r in local] == arrays["candidate_ids"].tolist()
            values.append(arrays["X"].astype(np.float64))
        assert len(local) == 5 and all(c["pid"] == pid for c in local)
        for r in local:
            rows.append(dict(r, alias=pid, candidate=r["candidate_id"], z_mm=r["slice_z_mm"]))
    return rows, np.vstack(values)


def load_training_sites(work, training, held):
    refs, ids, values = [], [], []
    for pid in training:
        assert pid != held
        gs = json.loads((work / f"{pid}-trainrefs.json").read_bytes())
        assert all(g["case"] == pid for g in gs)
        with np.load(work / f"{pid}-trainsites.npz", allow_pickle=False) as arrays:
            site_ids = arrays["site_ids"].tolist()
            assert {g["lesion"] for g in gs} == set(site_ids)
            values.append(arrays["X"].astype(np.float64))
        refs.extend(gs)
        ids.extend(site_ids)
    assert len(ids) == len(set(ids))
    return refs, ids, np.vstack(values)


def original_matcher():
    sys.path.insert(0, str(SCORER.parent))
    spec = importlib.util.spec_from_file_location("atlas_original_scorer", SCORER)
    original = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(original)
    return original.match


def calibrate(rows, scores, refs, match):
    thresholds = [None] + sorted(set(map(float, scores)), reverse=True)
    best = None
    for threshold in thresholds:
        called = [] if threshold is None else [c for c, s in zip(rows, scores, strict=True)
                                                if s >= threshold]
        matched = len(match(called, refs, None))
        unmatched = len(called) - matched
        if unmatched > 9:
            continue
        key = (matched, unmatched, np.inf if threshold is None else threshold)
        if best is None or key > best[0]:
            best = (key, dict(threshold=threshold, train_matched=matched,
                              train_unmatched=unmatched, train_selected=len(called)))
    return best[1]


def call(score, decision):
    threshold = decision["threshold"]
    return int(threshold is not None and score >= threshold)


def fit_fold(work, held, training):
    assert len(set(training)) == len(training) == 9 and held not in training
    match = original_matcher()
    train, candidate_x = load_candidates(work, training)
    refs, site_ids, site_x = load_training_sites(work, training, held)
    assert len(train) == 45 and {c["pid"] for c in train} == set(training)
    assert all(g["case"] in training for g in refs) and len(refs) == len(site_ids)

    # Running a single candidate against its references tests eligibility and removes
    # any competition between candidates for a lesion when assigning training targets.
    y_cand = np.array([bool(match([c], refs, None)) for c in train], dtype=np.int8)
    x = np.vstack([candidate_x, site_x])
    y = np.r_[y_cand, np.ones(len(site_ids), dtype=np.int8)]
    assert set(y) == {0, 1}
    with warnings.catch_warnings(), threadpool_limits(limits=1):
        warnings.simplefilter("error", ConvergenceWarning)
        scaler = StandardScaler()
        z = scaler.fit_transform(x)
        pca = PCA(n_components=min(8, x.shape[1], len(x) - 1),
                  svd_solver="full", whiten=False)
        # Using transform after fit makes train and held-out scores share the same path.
        pca.fit(z)
        pcs = pca.transform(z)
        model = LogisticRegression(C=1.0, class_weight="balanced", solver="lbfgs",
                                   fit_intercept=True, max_iter=2000, tol=1e-8, random_state=0)
        model.fit(pcs, y)
        assert model.classes_.tolist() == [0, 1] and model.l1_ratio == 0.0
        train_head_score = model.predict_proba(pcs[:len(train)])[:, 1]
        train_baseline_score = np.asarray([float(c["score"]) for c in train])
        head_decision = calibrate(train, train_head_score, refs, match)
        baseline_decision = calibrate(train, train_baseline_score, refs, match)

        # Only after all fit parameters and both thresholds are final do we access
        # the held-out patient's candidate vectors. No reference/center file is opened.
        test, test_x = load_candidates(work, [held])
        assert {c["pid"] for c in test} == {held}
        assert {c["candidate"] for c in train}.isdisjoint(c["candidate"] for c in test)
        test_head = model.predict_proba(pca.transform(scaler.transform(test_x)))[:, 1]
    assert np.isfinite(test_head).all() and np.all((0 <= test_head) & (test_head <= 1))
    fit_path = work / f"{held}.npz"
    np.savez_compressed(fit_path, scaler_mean=scaler.mean_, scaler_scale=scaler.scale_,
                        scaler_variance=scaler.var_, pca_mean=pca.mean_,
                        pca_components=pca.components_, pca_variance=pca.explained_variance_,
                        pca_variance_ratio=pca.explained_variance_ratio_,
                        pca_singular_values=pca.singular_values_, coef=model.coef_,
                        intercept=model.intercept_, classes=model.classes_)
    with np.load(fit_path, allow_pickle=False) as saved:
        z = (test_x - saved["scaler_mean"]) / saved["scaler_scale"]
        pcs = (z - saved["pca_mean"]) @ saved["pca_components"].T
        restored = expit((pcs @ saved["coef"].T + saved["intercept"]).ravel())
        np.testing.assert_allclose(restored, test_head, rtol=1e-11, atol=1e-12)

    oof = []
    for c, head in zip(test, test_head, strict=True):
        baseline = float(c["score"])
        oof.append(dict(pid=held, candidate_id=c["candidate"], x=c["x"], y=c["y"], z=c["z"],
                        baseline_score=c["score"], head_score=float(head),
                        baseline_cal_call=call(baseline, baseline_decision),
                        head_cal_call=call(head, head_decision)))
    write_json(work / f"{held}-oof.json", oof)
    counts = np.bincount(y, minlength=2)
    fold = dict(held_out_pid=held, training_pids=training, training_original_candidates=len(train),
                train_candidate_ids=[c["candidate"] for c in train],
                train_eligible_candidate_ids=[c["candidate"] for c, v in zip(train, y_cand) if v],
                train_site_ids=site_ids, train_sites=len(site_ids), train_references=len(refs),
                train_candidate_eligible=int(y_cand.sum()),
                train_candidate_unmatched=int((1-y_cand).sum()),
                train_total_examples=len(y), train_positive=int(counts[1]),
                train_reference_unmatched=int(counts[0]),
                class_weight_unmatched=len(y)/(2*counts[0]),
                class_weight_positive=len(y)/(2*counts[1]), input_features=x.shape[1],
                pca_components=pca.n_components_, fit_iterations=int(model.n_iter_[0]),
                threshold_calibration_candidate_count=len(train),
                baseline_calibration=baseline_decision, head_calibration=head_decision,
                scored_held_out_candidate_ids=[c["candidate"] for c in test],
                model_file=f"folds/{held}.npz", model_sha256=sha(fit_path))
    write_json(work / f"{held}-fold.json", fold)


def run():
    inputs, cases = freeze_inputs()
    # Build all outputs in private temporary storage. Publish freeze marker last.
    with tempfile.TemporaryDirectory(dir=HERE) as tmp:
        work = Path(tmp)
        partition(work, cases)
        folds, rows = [], []
        for held in cases:
            training = [p for p in cases if p != held]
            subprocess.run([sys.executable, "-B", str(Path(__file__).resolve()), "--fold",
                            str(work), held, *training], check=True)
            folds.append(json.loads((work / f"{held}-fold.json").read_bytes()))
            rows.extend(json.loads((work / f"{held}-oof.json").read_bytes()))
        assert len(rows) == len({r["candidate_id"] for r in rows}) == 50
        assert Counter(r["pid"] for r in rows) == {pid: 5 for pid in cases}
        assert Counter(p for f in folds for p in f["training_pids"]) == {pid: 9 for pid in cases}
        write_csv(work / "oof.csv", rows, OOF_COLUMNS)
        write_json(work / "folds.json", folds)
        outputs = {"oof.csv": sha(work / "oof.csv"), "folds.json": sha(work / "folds.json")}
        for f in folds:
            outputs[f["model_file"]] = f["model_sha256"]
        receipt = dict(frozen_utc=datetime.now(timezone.utc).isoformat(), cohort=cases,
                       oof_rows=len(rows), oof_sha256=outputs["oof.csv"], files=outputs,
                       inputs_sha256=inputs, protocol_sha256=PINNED[HERE / "protocol.json"],
                       amendment_sha256=PINNED[HERE / "amendment.json"],
                       versions=dict(python=sys.version.split()[0], numpy=np.__version__,
                                     sklearn=sklearn.__version__, scipy=scipy.__version__),
                       executable=sys.executable,
                       fold_isolation="10 fresh fit processes. Each opens 9 train reference/site shards and scores only 5 held-out candidate vectors after fitting and threshold selection. Administrative partition uses patient IDs to group arrays and references. It makes no training decisions.",
                       threshold_scale="Head and baseline use separate in-sample training thresholds (all score ties included). null threshold means no calls.")
        if (HERE / "frozen.json").exists():
            prior = json.loads((HERE / "frozen.json").read_bytes())
            assert prior["files"] == outputs and prior["inputs_sha256"] == inputs
            for name, digest in prior["files"].items():
                checked_hash(HERE / name, digest)
            print("Reproduced every frozen model, fold record, and out-of-fold score exactly.")
            return
        (HERE / "folds").mkdir(exist_ok=True)
        for f in folds:
            os.replace(work / f"{f['held_out_pid']}.npz", HERE / f["model_file"])
        for name in ("oof.csv", "folds.json"):
            os.replace(work / name, HERE / name)
        for name, digest in outputs.items():
            checked_hash(HERE / name, digest)
        write_json(work / "frozen.json", receipt)
        os.replace(work / "frozen.json", HERE / "frozen.json")
    print(f"Locked {len(rows)} OOF candidate scores, {len(folds)} patient folds, sha256 {outputs['oof.csv']}")


if __name__ == "__main__":
    if sys.argv[1:2] == ["--fold"]:
        fit_fold(Path(sys.argv[2]), sys.argv[3], sys.argv[4:])
    elif len(sys.argv) == 1:
        run()
    else:
        raise SystemExit("Usage: python train.py")

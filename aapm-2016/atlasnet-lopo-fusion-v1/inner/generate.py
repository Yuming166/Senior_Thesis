"""Recompute the nested held-out image-head scores using the frozen data and estimator recipe."""
import hashlib
import importlib.util
import itertools
import json
import os
import sys
import tempfile
import warnings
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"
sys.dont_write_bytecode = True
import numpy as np
from sklearn.decomposition import PCA
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
HEAD = HERE.parent.parent / "atlasnet-lopo-head-v1/heads"
spec = importlib.util.spec_from_file_location("previous_head_recipe", HEAD / "train.py")
prior = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prior)
COLUMNS = ["outer_pid", "inner_pid", "candidate_id", "baseline_score", "head_score", "x", "y", "z"]


def fit(shards, training, excluded, match):
    assert tuple(training) == tuple(sorted(set(training)))
    assert len(training) + len(excluded) == 10 and set(training).isdisjoint(excluded)
    # Each fit receives a private directory containing *only* its training patients.
    with tempfile.TemporaryDirectory(dir=shards.parent) as fit_dir:
        train_dir = Path(fit_dir)
        for pid in training:
            for suffix in ("candidates.json", "candidates.npz", "trainsites.npz", "trainrefs.json"):
                name = f"{pid}-{suffix}"
                (train_dir / name).hardlink_to(shards / name)
        assert {p.name.split("-")[0] for p in train_dir.iterdir()} == set(training)
        train, candidate_x = prior.load_candidates(train_dir, training)
        refs, sites, site_x = prior.load_training_sites(train_dir, training, excluded[0])
    assert {c["pid"] for c in train} == set(training)
    assert len(train) == len(training) * 5 and all(g["case"] in training for g in refs)
    assert {g["lesion"] for g in refs} == set(sites)
    eligible = np.array([bool(match([c], refs, None)) for c in train], dtype=np.int8)
    y = np.r_[eligible, np.ones(len(sites), dtype=np.int8)]
    x = np.vstack((candidate_x, site_x))
    assert set(y) == {0, 1}
    scaler = StandardScaler()
    z = scaler.fit_transform(x)
    pca = PCA(n_components=min(8, x.shape[1], len(x) - 1), svd_solver="full", whiten=False)
    pca.fit(z)
    pcs = pca.transform(z)
    head = LogisticRegression(C=1.0, class_weight="balanced", solver="lbfgs",
                              fit_intercept=True, max_iter=2000, tol=1e-8, random_state=0)
    head.fit(pcs, y)
    assert head.classes_.tolist() == [0, 1] and head.l1_ratio == 0.0
    parameters = hashlib.sha256()
    for array in (scaler.mean_, scaler.scale_, pca.mean_, pca.components_, head.coef_, head.intercept_):
        parameters.update(np.asarray(array, dtype="<f8", order="C").tobytes())
    record = dict(excluded_pids=list(excluded), training_pids=list(training),
                  train_candidate_ids=[c["candidate"] for c in train],
                  train_eligible_candidate_ids=[c["candidate"] for c, v in zip(train, eligible) if v],
                  train_site_ids=sites, training_candidates=len(train), training_sites=len(sites),
                  dimensions=list(x.shape), components=pca.n_components_,
                  model_parameters_sha256=parameters.hexdigest())
    return (scaler, pca, head), record


def predict(shards, inner_pid, outer_pid, fitted):
    scaler, pca, head = fitted
    rows, values = prior.load_candidates(shards, [inner_pid])
    scores = head.predict_proba(pca.transform(scaler.transform(values)))[:, 1]
    assert np.isfinite(scores).all() and np.all((scores >= 0) & (scores <= 1))
    return [dict(outer_pid=outer_pid, inner_pid=inner_pid, candidate_id=c["candidate_id"],
                 baseline_score=c["score"], head_score=float(score), x=c["x"], y=c["y"], z=c["z"])
            for c, score in zip(rows, scores, strict=True)]


def main():
    source, cases = prior.freeze_inputs()
    previous = json.loads((HEAD / "frozen.json").read_bytes())
    assert source == previous["inputs_sha256"]
    for path, value in previous["files"].items():
        prior.checked_hash(HEAD / path, value)
    with tempfile.TemporaryDirectory(dir=HERE) as work, threadpool_limits(limits=1), warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        work = Path(work)
        shards = work / "shards"
        shards.mkdir()
        prior.partition(shards, cases)
        match = prior.original_matcher()
        rows, folds = [], []
        for excluded in itertools.combinations(cases, 2):
            training = [pid for pid in cases if pid not in excluded]
            fitted, record = fit(shards, training, excluded, match)
            folds.append(record)
            for outer, inner in itertools.permutations(excluded):
                rows.extend(predict(shards, inner, outer, fitted))
        rows.sort(key=lambda row: (row["outer_pid"], row["inner_pid"]))
        assert Counter((r["outer_pid"], r["inner_pid"]) for r in rows) == {
            key: 5 for key in itertools.permutations(cases, 2)}
        assert len(rows) == len({(r["outer_pid"], r["candidate_id"]) for r in rows}) == 450
        # Only after all inner predictions are complete, recompute the 10 outer heads
        # and independently compare their predictions with the frozen single-LOPO output.
        old_rows = {r["candidate_id"]: r for r in prior.read_csv(HEAD / "oof.csv")}
        errors = []
        for held in cases:
            fitted, _ = fit(shards, [p for p in cases if p != held], [held], match)
            for row in predict(shards, held, held, fitted):
                old = old_rows[row["candidate_id"]]
                assert old["pid"] == held and all(row[k] == old[k] for k in ("x", "y", "z", "baseline_score"))
                errors.append(abs(row["head_score"] - float(old["head_score"])))
        assert len(errors) == 50 and max(errors) == 0.0
        prior.write_csv(work / "inner_oof.csv", rows, COLUMNS)
        prior.write_json(work / "folds.json", folds)
        files = {name: prior.sha(work / name) for name in ["inner_oof.csv", "folds.json"]}
        receipt = dict(inner_oof_sha256=files["inner_oof.csv"], files=files, cohort=cases,
                       inner_rows=len(rows), logical_inner_folds=90, distinct_pairwise_fits=45,
                       training_patients_per_pair=8, train_candidates_per_pair=40,
                       fit_recipe="Original candidate eligibility and positive lesion-center embeddings. Training-only standardization, 8 unwhitened full-SVD PCs, balanced L2 logistic regression (C=1). Baseline score excluded from estimator inputs.",
                       isolation="Only training-patient shards are available in each fit directory. The two excluded patients are scored separately following fit, emitting five candidates for the inner validation patient of each orientation.",
                       outer_replay=dict(outer_heads=10, tested_candidates=50,
                                         max_absolute_difference=max(errors), bitwise_score_equality=True,
                                         frozen_outer_sha256=previous["oof_sha256"],
                                         prior_scores_used_to_generate_inner_rows=False),
                       inputs_sha256=source, previous_heads_receipt_sha256=prior.sha(HEAD / "frozen.json"),
                       implementation_sha256=prior.sha(Path(__file__)), versions=previous["versions"])
        if (HERE / "frozen.json").exists():
            locked = json.loads((HERE / "frozen.json").read_bytes())
            assert receipt == {k: v for k, v in locked.items() if k != "frozen_utc"}
            for name, digest in files.items():
                prior.checked_hash(HERE / name, digest)
            print("Reproduced 450 nested scores and 45 fold records exactly.")
            return
        prior.write_json(work / "frozen.json", dict(frozen_utc=datetime.now(timezone.utc).isoformat(), **receipt))
        for name in [*files, "frozen.json"]:
            os.replace(work / name, HERE / name)
        print("Frozen nested scores:", len(rows), files["inner_oof.csv"])
        print("Reproduced 50 outer scores exactly.")


if __name__ == "__main__":
    main()

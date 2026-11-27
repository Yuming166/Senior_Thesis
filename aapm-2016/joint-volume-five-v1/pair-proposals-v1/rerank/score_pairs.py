"""Train patient-held-out five-layer readers and choose one candidate by image score."""
import csv
import os
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1]
SEEDS = ("primary", "repeat")
MODES = ("uncoupled", "joint")
KS = (1, 3, 5, 10)
SCENARIOS = ("empty", "nodules", "vessel")
TRAIN_K = 5


def write_csv(name, rows):
    dest = HERE / name
    tmp = dest.with_suffix(".partial.csv")
    with tmp.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp, dest)


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def load(seed, mode, sites, spacing, truth):
    path = HERE.parent / "proposals" / f"{seed}_{mode}.npz"
    with np.load(path) as bundle:
        np.testing.assert_array_equal(bundle["sites"], sites)
        xy = bundle["coords"]
        x = bundle["features"]
        valid = bundle["valid"].astype(bool)
    assert x.shape == (240, 3, 10, 55)
    assert xy.shape == (240, 3, 10, 2, 2)
    assert valid.shape == xy.shape[:3] and np.isfinite(x).all()
    assert np.array_equal((xy >= 0).all(axis=(-2, -1)), valid)
    # Match two unordered endpoints only for scoring and training labels.
    distance = (xy[..., None, :] - truth[:, None, None, None, :, :])
    distance = np.linalg.norm(distance * spacing[:, None, None, None, None, :], axis=-1)
    forward = np.maximum(distance[..., 0, 0], distance[..., 1, 1])
    reverse = np.maximum(distance[..., 0, 1], distance[..., 1, 0])
    error = np.minimum(forward, reverse)
    return dict(x=x, xy=xy, valid=valid, geo=valid & (error <= 3.5), error=error)


def fit_models(item, train):
    x = item["x"][train]
    n = len(x)
    y = item["geo"][train] & np.array([False, True, False])[None, :, None]
    old_y = y[:, :, 0].ravel()
    assert 0 < old_y.sum() < old_y.size
    frozen = make_pipeline(StandardScaler(), LogisticRegression(C=.2, class_weight="balanced",
                                                                  max_iter=600))
    frozen.fit(x[:, :, 0, :].reshape(-1, x.shape[-1]), old_y)
    valid = item["valid"][train, :, :TRAIN_K]
    count = valid.sum(axis=2, keepdims=True)
    w = (np.ones(valid.shape) / np.maximum(count, 1))[valid]
    labels = y[:, :, :TRAIN_K][valid]
    xx = x[:, :, :TRAIN_K][valid]
    assert w.sum() <= 3*n + 1e-6 and 0 < labels.sum() < labels.size
    balanced = w.copy()
    for outcome in (False, True):
        group = labels == outcome
        balanced[group] *= .5*w.sum() / w[group].sum()
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=.2, max_iter=600))
    clf.fit(xx, labels, standardscaler__sample_weight=w,
            logisticregression__sample_weight=balanced)
    meta = dict(training_top1_positives=int(old_y.sum()), top5_n_candidates=len(labels),
                top5_n_positive=int(labels.sum()), top5_n_scenes=int((count > 0).sum()),
                top5_nodules_with_positive=int(y[:, 1, :TRAIN_K].any(axis=1).sum()))
    return {"frozen": frozen, "rerank": clf}, meta


def all_scores(model, item, mask):
    features = item["x"][mask]
    scores = model.decision_function(features.reshape(-1, features.shape[-1])).reshape(features.shape[:-1])
    scores[~item["valid"][mask]] = -np.inf
    return scores


def choose(scores, k):
    ids = np.argmax(scores[..., :k], axis=-1)
    sel = np.take_along_axis(scores, ids[:, :, None], axis=2)[:, :, 0]
    valid = np.isfinite(sel)
    return ids, np.where(valid, sel, -1e6), valid


def check_legacy(detailed):
    old = {(r["seed"], r["mode"], r["site"], r["scenario"]): r
           for r in read_csv(BASE / "reader/逐场景盲搜.csv")
           if r["reader"] == "volume" and r["mode"] in MODES}
    max_score = 0.
    max_cut = 0.
    for r in detailed:
        if r["learner"] != "frozen" or r["K"] != 1:
            continue
        key = r["seed"], r["mode"], r["site"], r["scenario"]
        ref = old.pop(key)
        max_score = max(max_score, abs(r["score"]-float(ref["score"])))
        max_cut = max(max_cut, abs(r["empty_cal_cut"]-float(ref["empty_cal_cut"])))
        for col in ("x1","y1","x2","y2","cal_alarm","localized"):
            assert int(ref[col]) == r[col], (key, col)
    assert not old
    assert max_score < 1e-7 and max_cut < 1e-7, (max_score,max_cut)
    return max_score, max_cut


def main():
    with np.load(BASE / "data/input.npz") as f:
        sites, cases = f["site"], f["case"]
        spacing = np.c_[f["sx"], f["sy"]]
    with np.load(BASE / "data/reference.npz") as f:
        np.testing.assert_array_equal(f["site"], sites)
        truth = f["xy_truth"]
    train_item = load("primary", "standard", sites, spacing, truth)
    obs = {(seed, mode): load(seed, mode, sites, spacing, truth) for seed in SEEDS for mode in MODES}
    folds = {r["test_case"]: r for r in read_csv(BASE.parent/"action-evidence-v2/policy/folds.csv")
             if r["policy"] == "standard"}
    rows, audits = [], []
    for pat in np.unique(cases):
        fold = folds[pat]
        train = np.isin(cases, fold["training_cases"].split("|"))
        cal = cases == fold["calibration_case"]
        test = cases == pat
        assert train.sum()==72 and cal.sum()==24 and test.sum()==24
        assert (train.astype(int)+cal+test).max()==1
        models, meta = fit_models(train_item, train)
        for learner, model in models.items():
            for mode in MODES:
                cal_scores = all_scores(model, obs["primary", mode], cal)
                cutoffs = {}
                for k in KS:
                    _, c, _ = choose(cal_scores, k)
                    highs = np.sort(c[:, 0])[::-1]
                    cutoffs[k] = (highs[1]+highs[2])*.5
                    audits.append(dict(learner=learner,K=k,case=pat,mode=mode,
                                       training_cases=fold["training_cases"],calibration_case=fold["calibration_case"],
                                       calibration_empty_cut=cutoffs[k],calibration_empty_alarms=int((highs>cutoffs[k]).sum()),
                                       **meta))
                for seed in SEEDS:
                    item = obs[seed, mode]
                    test_scores = all_scores(model, item, test)
                    for k in KS:
                        chosen, best, valid = choose(test_scores, k)
                        cut = cutoffs[k]
                        for j,i in enumerate(np.flatnonzero(test)):
                            for t,scenario in enumerate(SCENARIOS):
                                p = chosen[j,t]
                                xy = item["xy"][i,t,p].ravel()
                                rows.append(dict(seed=seed,mode=mode,learner=learner,K=k,case=pat,site=sites[i],
                                                 scenario=scenario,score=best[j,t],localized=int(item["geo"][i,t,p]),
                                                 x1=int(xy[0]),y1=int(xy[1]),x2=int(xy[2]),y2=int(xy[3]),
                                                 empty_cal_cut=cut,cal_alarm=int(best[j,t]>cut),
                                                 selected_rank=int(p+1) if valid[j,t] else 0,
                                                 max_match_error_mm=float(item["error"][i,t,p]) if valid[j,t] else ""))
    assert len(rows) == 2*2*2*4*240*3
    diff, cutdiff = check_legacy(rows)
    write_csv("患者训练与阈值.csv",audits)
    write_csv("逐场景重排.csv",rows)
    print(f"{len(rows)} held-out records; maximum frozen K1 difference {diff:g}, cutoff {cutdiff:g}",flush=True)


if __name__ == "__main__":
    main()

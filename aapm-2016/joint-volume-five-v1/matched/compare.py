"""Compare patients' held-out local detections at identical empty-patch alarm budgets."""
import argparse
import csv
import hashlib
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
WORLDS = ("empty", "nodules", "vessel")
BASELINE = "uncoupled"
METHODS = (BASELINE, "joint")
SEEDS = ("primary", "repeat")


def save(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def read_scores(path, readers, modes=METHODS):
    results = {}
    with path.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            key = row["seed"], row["reader"], row["mode"]
            if key[1] not in readers or key[2] not in modes:
                continue
            site = (row["case"], row["site"])
            entry = results.setdefault(key, {}).setdefault(site, {})
            assert row["scenario"] in WORLDS and row["scenario"] not in entry
            entry[row["scenario"]] = row
    return results


def aligned(rows, sites):
    score = np.array([[float(rows[s][w]["score"]) for w in WORLDS] for s in sites])
    geo = np.array([[bool(int(rows[s][w]["localized"])) for w in WORLDS] for s in sites])
    assert np.isfinite(score).all()
    cut = np.array([float(rows[s]["empty"].get("empty_cal_cut", "nan")) for s in sites])
    return score, geo, cut


def ranked_alarms(scores, eligible, k, ties):
    # Only the empty-patch scores set the cut. The site-based tie breaker is shared
    # across methods and scenarios and is independent of image content.
    empty = scores[eligible, 0]
    site_keys = ties[eligible]
    rank = np.lexsort((site_keys, empty))[::-1]
    high, low = empty[rank[k - 1]], empty[rank[k]]
    if high == low:
        include_key = site_keys[rank[k - 1]]
        alarms = (scores[eligible] > high) | ((scores[eligible] == high) &
                                               (site_keys[:, None] >= include_key))
    else:
        cut = low + (high - low) / 2
        alarms = scores[eligible] > cut if cut < high else scores[eligible] >= high
    assert alarms[:, 0].sum() == k
    return alarms


def apply_rule(rule, scores, cases, cut, ties):
    if rule == "held_cal":
        assert np.isfinite(cut).all()
        return scores > cut[:, None]
    if rule == "pooled_24":
        return ranked_alarms(scores, np.ones(len(cases), bool), 24, ties)
    k = int(rule.split("_")[1])
    alarms = np.zeros_like(scores, dtype=bool)
    for case in np.unique(cases):
        mask = cases == case
        assert mask.sum() == 24
        alarms[mask] = ranked_alarms(scores, mask, k, ties)
    return alarms


def metrics(alarms, geo):
    return {"localized": geo[:, 1], "hits": geo[:, 1] & alarms[:, 1],
            "nodule_alarm": alarms[:, 1], "empty_alarm": alarms[:, 0],
            "vessel_alarm": alarms[:, 2], "vessel_split": geo[:, 2] & alarms[:, 2]}


def compare(source, target, readers):
    rows = read_scores(source, readers)
    target.mkdir(exist_ok=True)
    summaries, patients, sites_out, intervals = [], [], [], []
    sites = sorted(rows["primary", readers[0], BASELINE])
    cases = np.array([case for case, _ in sites])
    unique = np.unique(cases)
    assert len(unique) == 10 and len(sites) == 240
    ties = np.array([hashlib.sha256(f"aapm5/{c}/{s}".encode()).hexdigest() for c, s in sites])
    assert len(set(ties)) == 240
    bootstrap = np.random.default_rng(28114).integers(0, len(unique), (10000, len(unique)))
    for seed in SEEDS:
        for reader in readers:
            paired = {}
            for mode in METHODS:
                assert sorted(rows[seed, reader, mode]) == sites
                score, geo, cal_cut = aligned(rows[seed, reader, mode], sites)
                rules = ["case_2", "case_1", "case_3", "pooled_24"]
                if np.isfinite(cal_cut).all():
                    rules.append("held_cal")
                for rule in rules:
                    alarm = apply_rule(rule, score, cases, cal_cut, ties)
                    paired[mode, rule] = metrics(alarm, geo)
                    base = dict(seed=seed, reader=reader, mode=mode, rule=rule)
                    vals = paired[mode, rule]
                    summaries.append(dict(**base, **{k: int(v.sum()) for k,v in vals.items()}))
                    for case in unique:
                        group = cases == case
                        patients.append(dict(**base, case=case, **{k: int(v[group].sum()) for k,v in vals.items()}))
                    if rule == "case_2" and reader == "volume":
                        for i, (c,s) in enumerate(sites):
                            sites_out.append(dict(**base, case=c, site=s, **{k: int(v[i]) for k,v in vals.items()}))
            for rule in (r for m,r in paired if m == BASELINE):
                for metric, first in paired[BASELINE, rule].items():
                    second = paired["joint", rule][metric]
                    diff = second.astype(float) - first
                    per_case = np.array([diff[cases == case].mean()*100 for case in unique])
                    lo, hi = np.quantile(per_case[bootstrap].mean(axis=1), [.025, .975])
                    intervals.append(dict(seed=seed,reader=reader,rule=rule,metric=metric,
                                          independent=int(first.sum()),joint=int(second.sum()),
                                          gained=int((second&~first).sum()),lost=int((first&~second).sum()),
                                          delta_pp=round(per_case.mean(),4),low_pp=round(lo,4) if rule != "pooled_24" else "",
                                          high_pp=round(hi,4) if rule != "pooled_24" else ""))
    if target == HERE:
        controls = read_scores(source, ["volume"], ["standard","raw"])
        for (seed, reader, mode), entries in controls.items():
            assert sorted(entries) == sites
            score, geo, cut = aligned(entries, sites)
            for rule in ["case_2","case_1","case_3","pooled_24","held_cal"]:
                vals = metrics(apply_rule(rule, score, cases, cut, ties), geo)
                summaries.append(dict(seed=seed, reader=reader, mode=mode, rule=rule,
                                      **{k: int(v.sum()) for k,v in vals.items()}))
        seeds = {"primary":"首轮","repeat":"复验","fixed":"固定输入"}
        methods = {"raw":"原始低剂量","standard":"标准生成","uncoupled":"逐层独立增强","joint":"五层联合生成"}
        rules = {"case_2":"每患者 2/24（主）","case_1":"每患者 1/24","case_3":"每患者 3/24",
                 "pooled_24":"全体 24/240","held_cal":"独立患者预校准"}
        save(target/"五层盲检中文主表.csv", [
             {"轮次":seeds[r["seed"]],"工作点":rules[r["rule"]],"方法":methods[r["mode"]],
              "双灶两点定位正确":r["localized"],"双灶正确定位且报警":r["hits"],
              "空背景报警":r["empty_alarm"],"分叉场景任意双灶报警":r["vessel_alarm"],
              "分叉两支同址误判双灶":r["vessel_split"],"每种场景位置数":240}
             for r in summaries if r["reader"]=="volume"])
    save(target/"等误报汇总.csv", summaries)
    save(target/"各患者等误报.csv", patients)
    save(target/"主要工作点逐位置.csv",sites_out)
    save(target/"方法配对差.csv", intervals)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--previous", action="store_true")
    args = parser.parse_args()
    path = HERE.parent
    if args.previous:
        compare(path.parent/"joint-volume-v1/reader/逐场景盲搜.csv", HERE/"旧三层", ["volume"])
    else:
        compare(path/"reader/逐场景盲搜.csv", HERE, ["volume","inner3"])

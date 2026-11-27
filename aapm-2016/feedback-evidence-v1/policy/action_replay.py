"""Reproduce blind-state, full-information action replay. Run with the detectors-v1 environment."""
from pathlib import Path
import csv
import sys
import argparse
import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge

OUT = Path(__file__).resolve().parent
DATA = OUT.parents[1]
sys.path.insert(0, str(DATA / 'feedback-study-v2/topology'))
from topology import bg, types, synthsignals, filt, extract_pairs, ix, iy
from adjacent import getfeature

def write(filename, rows):
    with (OUT / filename).open('w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)

def features():
    with (DATA / 'feedback-study-v2/topology/all-pair-locations.csv').open(encoding='utf-8-sig') as f:
        outcomes = {(a['site'], a['scenario'], a['strategy']): (float(a['score']), int(a['found'])) for a in csv.DictReader(f)}
    case_ids, conds, center, context, found, scores, sites = [], [], [], [], [], [], []
    for idx, site in enumerate(bg['site']):
        case, site = str(bg['case'][idx]), str(site)
        sx, sy = float(bg['sx'][idx]), float(bg['sy'][idx])
        local_index = int(np.sum(bg['case'][:idx] == case))
        signals, _, _, _ = synthsignals(site, sx, sy, local_index)
        volumes = bg['q'][idx][None] + signals
        mask = np.hypot(ix*sx, iy*sy) <= 12
        for typ, v in zip(types, volumes):
            dog = filt(v, 3.6, sx, sy) - filt(v, 1.15, sx, sy)
            _, first, second = extract_pairs(dog[1:2], mask, sx, sy)
            p, q = first[0], second[0]
            sc = filt(v, 4.1, sx, sy) - filt(v, 1.35, sx, sy)
            cf = getfeature(v, np.repeat(sc[1:2], 3, axis=0), sx, sy, p, q)
            # dist, center response, center bridge, center inner signal, left/right asymmetry
            cc = np.r_[cf[[0,2,6,10,12]], dog[1, p[0], p[1]], dog[1, q[0], q[1]]]
            center.append(cc)
            context.append(np.r_[cc, getfeature(v, sc, sx, sy, p, q)])
            case_ids.append(case); conds.append(typ); sites.append(site)
            vals = [outcomes[site, typ, arm] for arm in ['random', 'feedback']]
            scores.append([v[0] for v in vals]); found.append([v[1] for v in vals])
    return tuple(map(np.array, (case_ids, conds, center, context, scores, found, sites)))

def q90(scores):
    return np.quantile(scores, .9, method='inverted_cdf')

def main(reward_for_match=1):
    case, typ, central, adjacent, scores, found, sites = features()
    cases = np.unique(case)
    assert len(cases) == 10 and len(scores) == 1200 and np.isfinite(adjacent).all()
    pos = typ == 'two'
    valid = pos[:, None] & found.astype(bool)
    def train(train_mask, test_mask):
        cutoff = q90(scores[train_mask & (typ=='uninserted'), 0])
        utility = (scores > cutoff) * np.where(valid, float(reward_for_match), -1.)
        delta = utility[:, 1] - utility[:, 0]
        result = {'标准生成': np.zeros(test_mask.sum(), dtype=int), '全部定向': np.ones(test_mask.sum(), dtype=int),
                  '训练病例最优固定动作': np.full(test_mask.sum(), int(delta[train_mask].mean()>0))}
        for n, x in [('中心层策略', central), ('三层策略', adjacent)]:
            model = make_pipeline(StandardScaler(), Ridge(alpha=50))
            model.fit(x[train_mask], delta[train_mask])
            result[n] = (model.predict(x[test_mask]) > 0).astype(int)
        return result, cutoff, utility
    records, outputs = [], []
    def measure(name, case_name, rule, tv, alpha, cuts):
        alpha = np.broadcast_to(np.asarray(alpha, dtype=float), (len(tv),))
        weights = np.stack((1-alpha, alpha), axis=1)
        fire = scores[tv] > cuts
        loc = fire * found[tv]
        good = fire * valid[tv]
        measures = {
            '选择定向次数': alpha.sum(), '双灶正确': (weights[pos[tv]]*loc[pos[tv]]).sum(),
            '双灶错位报警': (weights[pos[tv]]*(fire-loc)[pos[tv]]).sum(),
            '暗分叉两支误拆': (weights[typ[tv]=='y_dark']*loc[typ[tv]=='y_dark']).sum(),
            '无插入报警': (weights[typ[tv]=='uninserted']*fire[typ[tv]=='uninserted']).sum(),
            '总报警': (weights*fire).sum(), '净效用': (weights*((1+reward_for_match)*good.astype(float)-fire)).sum()
        }
        records.append({'病例': case_name, '阈值': rule, '策略': name, **measures})
    for ci, target in enumerate(cases):
        pool = cases[(np.arange(len(cases))%2 == ci%2) & (cases != target)]
        tr, te = np.isin(case, pool), case == target
        assert len(pool)==4 and tr.sum()==480 and te.sum()==120
        choices, threshold, utility = train(tr, te)
        tv = np.flatnonzero(te)
        choices['同编辑率随机路由'] = np.repeat(choices['三层策略'].mean(), len(tv))
        choices['事后两动作上界'] = (utility[tv,1] > utility[tv,0]).astype(int)
        inner = {}
        for inner_target in pool:
            ins = case == inner_target
            ids = np.flatnonzero(ins)
            inner_choices, _, _ = train(tr & ~ins, ins)
            for name, acts in inner_choices.items():
                inner.setdefault(name, []).extend(scores[ids[typ[ids]=='uninserted'], acts[typ[ids]=='uninserted']].tolist())
        for name, acts in choices.items():
            measure(name, target, '共用阈值', tv, acts, threshold)
            if name in inner:
                measure(name, target, '各策略内层背景校准', tv, acts, q90(inner[name]))
        for i, idx in enumerate(tv):
            outputs.append({'病例': target, '位置': sites[idx], '条件': typ[idx], '中心层授权': choices['中心层策略'][i],
                            '三层授权': choices['三层策略'][i], '标准得分': scores[idx,0], '定向得分': scores[idx,1],
                            '共同阈值': threshold, '标准收益': utility[idx,0], '定向收益': utility[idx,1]})
    if reward_for_match == 1:
        write('策略逐病例.csv', records)
        write('成对动作回放.csv', outputs)
    summary, paired = [], []
    endpoints = list(records[0])[3:]
    rng = np.random.default_rng(402)
    boots = rng.integers(0, 10, (10000, 10))
    for rule, name in dict.fromkeys((x['阈值'],x['策略']) for x in records):
        cur = [x for x in records if x['阈值']==rule and x['策略']==name]
        summary.append({'阈值':rule,'策略':name,**{k: round(sum(z[k] for z in cur),3) for k in endpoints}})
        if name!='三层策略':
            continue
        for baseline in ['标准生成','中心层策略','同编辑率随机路由','训练病例最优固定动作']:
            ref = [x for x in records if x['阈值']==rule and x['策略']==baseline]
            if not ref:
                continue
            for k in endpoints[1:]:
                dif = np.array([x[k]-y[k] for x,y in zip(cur,ref,strict=True)])
                lo,hi=np.quantile(dif[boots].mean(1),[.025,.975])
                paired.append({'阈值':rule,'三层比较对象':baseline,'终点':k,'每病例平均差':round(dif.mean(),3),'患者重抽样下限':round(lo,3),'患者重抽样上限':round(hi,3)})
    if reward_for_match == 1:
        write('策略汇总.csv', summary)
        write('患者配对差.csv', paired)
    else:
        write(f'敏感性_命中奖励{reward_for_match}.csv',summary)
    for row in summary:
        print(*row.values())
if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--reward-for-match', type=int, default=1, choices=[1, 2, 4, 8])
    main(parser.parse_args().reward_for_match)

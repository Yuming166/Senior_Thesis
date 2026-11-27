"""Recompute each weight from the other nine patients using a separate evaluation implementation."""
import json
from pathlib import Path

from verify_targets import Matcher, read, sha


root=Path(__file__).resolve().parents[1]
data=root.parent


def main():
    inner=read(root/'inner/inner_oof.csv')
    fused=read(root/'fusion/oof.csv')
    points=read(data/'atlasnet-ld-blind-v1/candidates/primary.csv')
    by_id={r['candidate_id']:r for r in points}
    cases=sorted({r['pid'] for r in points})
    references=read(data/'blind-astra-v1/results/reference.csv')
    assert sha(root/'inner/inner_oof.csv')==json.loads((root/'inner/frozen.json').read_text())['inner_oof_sha256']
    result=[]
    for held in cases:
        rows=[r for r in inner if r['outer_pid']==held]
        assert len(rows)==45 and {r['inner_pid'] for r in rows}==(set(cases)-{held})
        train=[]
        for r in rows:
            p=by_id[r['candidate_id']]
            assert p['pid']==r['inner_pid'] and p['pid']!=held
            train.append(dict(p,base=float(r['baseline_score']),head=float(r['head_score'])))
        matcher=Matcher(train,[r for r in references if r['case']!=held])
        values=[]
        for k in range(21):
            w=k/20
            s=[(1-w)*r['base']+w*r['head'] for r in train]
            curve=[(None,matcher.score([]))]
            for cut in sorted(set(s),reverse=True):
                curve.append((cut,matcher.score([r for r,v in zip(train,s) if v>=cut])))
            def best(budget):
                return max((state['tp'],state['fp'],float('inf') if cut is None else cut)
                           for cut,state in curve if state['fp']<=budget)
            p9=best(9)
            values.append((p9[0],best(5)[0]+best(18)[0],-k,p9[2]))
        primary,secondary,negative,cutoff=max(values)
        w=-negative/20
        test=[r for r in fused if r['pid']==held]
        assert len(test)==5 and all(abs(float(r['w_head'])-w)<1e-12 for r in test)
        for row in test:
            expected=float(row['fusion_score'])>=cutoff
            assert expected == (str(row['fusion_cal_call']).lower() in ('1','true','1.0'))
        ties=[-v[2]/20 for v in values if v[:2]==(primary,secondary)]
        result.append(dict(held=held,head_weight=w,first_two_criteria_ties=sorted(ties),
                           train_matches=primary,recomputed_cutoff=cutoff))
    (root/'audit/内层择权复核.json').write_text(json.dumps(result,indent=2)+'\n')
    print('All 10 weight selections and 50 training-only threshold calls match independent computation.')


if __name__=='__main__':
    main()

"""Attribute low-alarm differences using saved candidates and strict spatial correspondences."""
import nibabel as nib
import numpy as np
from scipy.spatial.distance import cdist

from common3d_data import EXP, setup
from multi_common import EXP as MULTI
from multi_eval import frontier, point
from shared_common import cohorts, read, write_rows
from shared_score import freeze, refs, source, spatial


ARMS=("founddiff","multi_A_time","selective")
BUDGETS=(4,8)


def data(observer):
    packs={a:{} for a in ARMS}
    spacing={}
    for c in cohorts()["validation"]:
        for a in ARMS:
            file,_=source(c,a,"validation")
            image=nib.load(file)
            spacing[c]=tuple(map(float,image.header.get_zooms()[:2]))
            annotations,_=refs(c,image)
            if observer=="atlas":
                p=freeze(c,a,"validation")
            else:
                p=read(MULTI/"clip"/a/(c+".json"))["candidates"]
            assert p is not None
            packs[a][c]=(p,annotations)
    return packs,spacing


def pick(curve,n):
    return max((r for r in curve if r["unmatched"]<=n),
               key=lambda r:(r["metastases"],-r["unmatched"],r["threshold"]))


def loc(q):
    if q is None:
        return dict(candidate="",score="",x="",y="",z_mm="",rank="")
    return {k:q.get(k,"") for k in ("candidate","score","x","y","z_mm","rank")}


def regular(observer,packs):
    case_rows=[]
    lesions=[]
    alarms=[]
    position=[]
    for arm,pack in packs.items():
        curve=list(frontier(pack))
        for budget in BUDGETS:
            state=pick(curve,budget)
            for case,(hit,n,_) in point(pack,state["threshold"]).items():
                case_rows.append(dict(observer=observer,arm=arm,total_budget=budget,case=case,
                     cutoff=state["threshold"],unmatched=n,hit="|".join(sorted(hit))))
        # Scan the attained thresholds. At each one, honor the original one-to-one matching.
        kept={}
        left={}
        for state in curve:
            cut=state["threshold"]
            for c,(p,g) in pack.items():
                sel=[q for q in p if q["score"]>=cut]
                match=spatial.assignments(sel,g,[c])
                kept[cut,c]=match
                left[cut,c]=[q for q in sel if q["candidate"] not in match]
        for c,(p,marks) in pack.items():
            for mark in marks:
                if mark["diagnosis"]!="Cancer (metastasis)":
                    continue
                l=mark["lesion"]
                eligible=[q for q in p if spatial.errors(q,mark)["eligible"]]
                best=max(eligible,key=lambda q:q["score"],default=None)
                entry=min((state for state in curve if l in kept[state["threshold"],c].values()),
                          key=lambda q:(q["unmatched"],-q["threshold"]),default=None)
                evidence={} if best is None else spatial.errors(best,mark)
                cut=float(best["score"]) if best is not None else None
                burden=sum(len(left[cut,cc]) for cc in pack) if cut is not None else ""
                mk=kept[cut,c] if cut is not None else {}
                selected=next((q for q in p if mk.get(q["candidate"])==l),None)
                lesions.append(dict(observer=observer,arm=arm,case=c,lesion=l,eligible=len(eligible),
                    **loc(best),xy_error_mm=evidence.get("xy_error_mm",""),z_error_mm=evidence.get("z_error_mm",""),
                    hit_at_best_score=int(selected is not None),alarms_at_best_score=burden,
                    minimum_attainable_unmatched=entry["unmatched"] if entry else "",
                    min_burden_threshold=entry["threshold"] if entry else ""))
                if l not in ("L160_1","L160_3") or cut is None:
                    continue
                for cc in pack:
                    for q in left[cut,cc]:
                        alarms.append(dict(observer=observer,arm=arm,lesion=l,case=cc,
                            lesion_cutoff=cut,strictly_above=int(q["score"]>cut),**loc(q)))
        for c,(p,g) in pack.items():
            matching=kept[min(x["threshold"] for x in curve),c]
            for q in p:
                position.append(dict(observer=observer,arm=arm,case=c,match_full_pool=matching.get(q["candidate"],""),
                              has_eligible_verified_label=int(any(spatial.errors(q,x)["eligible"] for x in g)),**loc(q)))
    return case_rows,lesions,alarms,position


def corresponding(p,q,spacing):
    if not p or not q:
        return []
    sx,sy=spacing
    def mm(arr):
        return [(i["x"]*sx,i["y"]*sy,i["z_mm"]) for i in arr]
    d=cdist(mm(p),mm(q))
    first=d.argmin(axis=1)
    reverse=d.argmin(axis=0)
    out=[]
    for i,j in enumerate(first):
        if reverse[j]!=i or d[i,j]>5.0:
            continue
        if len(q)>1 and np.partition(d[i],1)[1]-d[i,j]<1.0:
            continue
        if len(p)>1 and np.partition(d[:,j],1)[1]-d[i,j]<1.0:
            continue
        out.append((i,int(j),float(d[i,j])))
    return out


def comparison(observer,packs,scale):
    pairs=[]
    unmatched=[]
    counter=[]
    for variant in ARMS[1:]:
        cases={}
        for c,(p,labels) in packs["founddiff"].items():
            q,_=packs[variant][c]
            candidate=corresponding(p,q,scale[c])
            a={x["lesion"]:x for x in labels}
            def eligibility(z):
                return {g["lesion"] for g in labels if spatial.errors(z,g)["eligible"]}
            accepted=[(i,j,d) for i,j,d in candidate if eligibility(p[i])==eligibility(q[j])]
            pairs_at_fd=spatial.assignments([p[i] for i,_,_ in accepted],labels,[c])
            pairs_at_variant=spatial.assignments([q[j] for _,j,_ in accepted],labels,[c])
            ok=[(i,j,d) for i,j,d in accepted
                if pairs_at_fd.get(p[i]["candidate"])==pairs_at_variant.get(q[j]["candidate"])]
            used_a=set(i for i,_,_ in ok)
            used_b=set(j for _,j,_ in ok)
            for k,items,used in (("founddiff",p,used_a),(variant,q,used_b)):
                for j,item in enumerate(items):
                    if j not in used:
                        unmatched.append(dict(observer=observer,variant=variant,case=c,arm=k,
                            eligible_labels="|".join(sorted(eligibility(item))),**loc(item)))
            collected=[]
            for i,j,d in ok:
                u,v=p[i],q[j]
                label=pairs_at_fd.get(u["candidate"],"")
                group=("metastasis" if a[label]["diagnosis"]=="Cancer (metastasis)" else "other_verified") if label else "unmatched"
                pairs.append(dict(observer=observer,variant=variant,case=c,base_id=u["candidate"],variant_id=v["candidate"],
                     match_distance_mm=d,membership=group,label=label,base_score=u["score"],variant_score=v["score"]))
                collected.append((u,v,group))
            cases[c]=(collected,labels)
        for use_met,use_alarms in ((False,False),(True,False),(False,True),(True,True)):
            mapped={c:([dict(u,score=v["score"] if (category=="metastasis" and use_met)
                                             or (category=="unmatched" and use_alarms) else u["score"])
                        for u,v,category in pp],g) for c,(pp,g) in cases.items()}
            curve=list(frontier(mapped))
            for n in BUDGETS:
                s=pick(curve,n)
                hits=point(mapped,s["threshold"])
                counter.append(dict(observer=observer,variant=variant,metastasis_scores_from_variant=int(use_met),
                    unmatched_scores_from_variant=int(use_alarms),pool="fixed common positions; verified non-metastases unchanged",
                    candidates=sum(len(p) for p,_ in mapped.values()),total_budget=n,attained_alarms=s["unmatched"],
                    metastases=s["metastases"],cutoff=s["threshold"],
                    hit="|".join(sorted(x for h,_,_ in hits.values() for x in h))))
    return pairs,unmatched,counter


def run():
    setup()
    output=[[] for _ in range(7)]
    names=("工作点患者归因","真实灶候选与最小报警","L160目标分数以上报警","候选坐标与临床匹配",
           "跨方法可靠对应","跨方法未可靠对应","公共候选离线分数替换")
    for mode in ("atlas","clip"):
        p,spacing=data(mode)
        for bucket,group in zip(output,(*regular(mode,p),*comparison(mode,p,spacing)),strict=True):
            bucket.extend(group)
    for name,rows in zip(names,output,strict=True):
        write_rows(EXP/"results"/(name+".csv"),rows)
    print([len(r) for r in output],flush=True)


if __name__=="__main__":
    run()

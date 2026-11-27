"""Keep the original candidate extraction and one-to-one reference matching."""
import sys
from pathlib import Path
from local_contrast import read, write, root, project
sys.path[:0]=[str(project/'detectors-v1/code'),str(project/'blind-astra-v1/code')]
import candidates
from score import match

def main():
    old=project/'detectors-v1/runs/clip_universal'
    new=root/'runs/clip_universal'
    candidates.root=root
    candidates.main('clip_universal')
    refs=read(project/'blind-astra-v1/results/reference.csv')
    groups={r['病灶']:r['分组'] for r in read(root/'results/逐病灶局部对比度.csv')}
    results=[]
    pair=[]
    ids={}
    for cut,p in [(0.5,old),(0.3,new)]:
        cs=read(p/'candidates.csv');matched=match(cs,refs,None); hits=set(matched.values())
        ids[cut]=hits
        counts={g:sum(groups[h]==g for h in hits) for g in set(groups.values())}
        results.append({'肿瘤分数阈值':cut,'候选':len(cs),'命中':len(hits),'漏检':len(refs)-len(hits),'未匹配候选':len(cs)-len(hits),'误报每例':(len(cs)-len(hits))/10,
                        '原17处中命中':counts['仅常规剂量检出']+counts['两种剂量均漏'],'原7处中命中':counts['仅常规剂量检出'],
                        '转移灶命中':sum(r['lesion'] in hits and r['diagnosis']=='Cancer (metastasis)' for r in refs)})
    assert len(ids[.5])==12 and results[0]['未匹配候选']==87
    for g in refs:
        h=g['lesion']
        pair.append({'病灶':h,'原分组':groups[h],'0.50命中':int(h in ids[.5]),'0.30命中':int(h in ids[.3])})
    write(root/'results/CLIP阈值复测.csv',results)
    write(root/'results/逐病灶阈值对照.csv',pair)
    print(results,'gains',ids[.3]-ids[.5],'loss',ids[.5]-ids[.3])
if __name__=='__main__':main()

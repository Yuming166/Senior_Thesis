from score import HERE,read_csv,write_csv
from collections import defaultdict
def main():
    source=read_csv(HERE/'首候选逐场景.csv')
    lookup=defaultdict(dict)
    for r in source:
        if r['condition']=='nodules':
            lookup[r['arm'],r['site']][int(r['seed'])]=int(r['geometry'])-int(r['standard_geometry'])
    counts=[]
    for arm in {a for a,site in lookup}:
        cases=[v for (a,_),v in lookup.items() if a==arm and len(v)==2]
        counts.append(dict(arm=arm,sites=len(cases),repeat_rescues=sum(x[1]==x[2]==1 for x in cases),repeat_losses=sum(x[1]==x[2]==-1 for x in cases),
            gain_turns_loss=sum(x[1]==1 and x[2]==-1 for x in cases),loss_turns_gain=sum(x[1]==-1 and x[2]==1 for x in cases)))
    write_csv('跨种子定位方向重现.csv',sorted(counts,key=lambda z:z['arm']))
if __name__=='__main__':main()

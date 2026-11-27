from collections import defaultdict
from score import HERE,read_csv,write_csv
def main():
    source=read_csv(HERE/'首候选逐场景.csv')
    groups=defaultdict(dict)
    for row in source:
        if row['condition']=='nodules':
            groups[row['seed'],row['arm']][row['site']]=float(row['err_mm'])
    summary=[]
    for (seed,arm),er in groups.items():
        baseline=groups[seed,'standard']
        for tolerance in (2.5,3.5,4.5,6.0):
            gains={i for i in er if er[i]<=tolerance<baseline[i]}
            losses={i for i in er if baseline[i]<=tolerance<er[i]}
            summary.append(dict(seed=seed,arm=arm,tolerance_mm=tolerance,
                corrected=len(gains),displaced=len(losses),net=len(gains)-len(losses)))
    write_csv('定位容限敏感性.csv',summary)
if __name__=='__main__':main()

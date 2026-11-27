"""Exploratory descriptive trade-off over standard fixed upper bounds for both negatives."""
from score import HERE,read_csv,write_csv
import numpy as np
def main():
    raw=read_csv(HERE/'首候选逐场景.csv')
    out=[]
    for seed,arm in dict.fromkeys((r['seed'],r['arm']) for r in raw):
        a=[r for r in raw if r['seed']==seed and r['arm']==arm]
        for fraction in [.025,.05,.10,.20]:
            cutoff=max(np.quantile([float(r['score']) for r in a if r['condition']==c],1.-fraction,method='inverted_cdf') for c in ['empty','vessel'])
            keep=[r for r in a if float(r['score'])>cutoff]
            cnt=lambda c,loc:sum(r['condition']==c and (not loc or int(r['geometry'])) for r in keep)
            out.append(dict(seed=seed,arm=arm,each_negative_max_fraction=fraction,cutoff=cutoff,
                nodules_located=cnt('nodules',True),empty_alarm=cnt('empty',False),
                vessel_alarm=cnt('vessel',False),vessel_false_pair=cnt('vessel',True)))
    write_csv('事后双负上限曲线.csv',out)
if __name__=='__main__':main()

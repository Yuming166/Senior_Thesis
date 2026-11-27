"""Pairwise transitions at the pre-specified fixed rank. No threshold selection here."""
import csv
from pathlib import Path
from collections import defaultdict
from score import HERE,read_csv,write_csv

def main():
    rows=read_csv(HERE/'首候选逐场景.csv')
    group=defaultdict(dict)
    for z in rows:
        group[int(z['seed']),z['arm'],z['condition']][z['site']]=z
    out=[]
    for s in (1,2):
        for b in ('standard','old','center','wrong','twin'):
            for c in ('empty','nodules','vessel'):
                aa=group[s,'matched',c]; bb=group[s,b,c]
                if not bb:continue
                assert aa.keys()==bb.keys()
                for target in ['alarm','geometry','detected']:
                    if c=='empty' and target!='alarm':continue
                    def ok(z):
                        return int(z['alarm'])*int(z['geometry']) if target=='detected' else int(z[target])
                    a=[ok(aa[i]) for i in aa]; d=[ok(bb[i]) for i in aa]
                    out.append(dict(seed=s,comparison='matched-minus-'+b,scene=c,metric=target,baseline=sum(d),matched=sum(a),
                                    up=sum(i and not j for i,j in zip(a,d)),down=sum(j and not i for i,j in zip(a,d)),net=sum(a)-sum(d)))
    write_csv('首候选成对翻转.csv',out)
if __name__=='__main__':main()

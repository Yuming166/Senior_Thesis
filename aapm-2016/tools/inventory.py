"""Summarize archive coverage, export published training labels, and validate slice IDs."""
from collections import Counter
import csv
from pathlib import Path
import re
import zipfile
from prepare import ARCH,ROOT,parse_table

def save(path,rows):
    with path.open('w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)

def main():
    rows={}
    for archive in ('train-full','train-quarter','test-quarter'):
        with zipfile.ZipFile(ARCH/(archive+'.zip')) as z:
            counts=Counter()
            for name in z.namelist():
                if not name.upper().endswith('.IMA'):continue
                case=re.search(r'(?:^|/)(L\d{3})/',name)[1];counts[case]+=1
            for case,n in counts.items():
                row=rows.setdefault(case,dict(case=case,split=archive.split('-')[0],full_slices=0,quarter_slices=0))
                row['full_slices' if 'full' in archive else 'quarter_slices']=n
    train=[r for r in rows.values() if r['split']=='train']
    test=[r for r in rows.values() if r['split']=='test']
    assert len(train)==10 and len(test)==20 and all(r['full_slices']==r['quarter_slices'] for r in train)
    with zipfile.ZipFile(ARCH/'train-labels.zip') as z:
        labels=list(parse_table(z).values());save(ROOT/'training-lesions.csv',labels)
    count=Counter(r['case'] for r in labels)
    for r in train:r['training_annotations']=count[r['case']]
    for r in test:r['training_annotations']=''
    save(ROOT/'inventory.csv',sorted(rows.values(),key=lambda r:(r['split']!='train',r['case'])))
    print('training/test counts',len(train),len(test),'image counts',sum(r['quarter_slices'] for r in train),sum(r['quarter_slices'] for r in test),'training labels',len(labels))
if __name__=='__main__':main()

"""Compare the fixed reference and all five previously locked prediction sets."""
from collections import Counter
import csv, sys
from pathlib import Path
from candidates import root,tasks,csvwrite

def read(p):
    with p.open() as f:return list(csv.DictReader(f))

def main():
    out=root/'results'
    old=root.parent/'blind-astra-v1/results'
    paired=read(old/'paired-lesions.csv')
    pt=read(old/'paired-patients.csv')
    image_hits=read(out/'per_lesion.csv')
    image_pt=read(out/'per_patient.csv')
    models=[*tasks,'astra','sol']
    by_lesion={(r['model'],r['lesion']):int(r['detected']) for r in image_hits}
    by_lesion.update({(m,r['lesion']):int(r[m]) for r in paired for m in ('sol','astra')})
    rows=[dict(case=r['case'],lesion=r['lesion'],diagnosis=r['diagnosis'],**{m:by_lesion[m,r['lesion']] for m in models}) for r in paired]
    csvwrite(out/'paired_lesions.csv',rows,rows[0].keys())
    by_type=[]
    for diagnosis in sorted({r['diagnosis'] for r in rows}):
        group=[r for r in rows if r['diagnosis']==diagnosis]
        by_type.append({'diagnosis':diagnosis,'reference':len(group),**{m:sum(r[m] for r in group) for m in models}})
    csvwrite(out/'by_diagnosis.csv',by_type,by_type[0].keys())
    images={(r['model'],r['case']): r for r in image_pt}
    rows=[]
    for r in pt:
        row={'case':r['case'],'reference':int(r['references'])}
        for m in models:
            for metric in ['tp','fp']:
                row[m+'_'+metric]=int(images[m,r['case']][metric] if m in tasks else r[m+'_'+metric])
        rows.append(row)
    csvwrite(out/'paired_patients.csv',rows,rows[0].keys())
    assert len(rows)==10 and sum(r['reference'] for r in rows)==31
    combined=[]
    for m in models:
        tp=sum(r[m+'_tp'] for r in rows)
        fp=sum(r[m+'_fp'] for r in rows)
        mets=[r for r in paired if r['diagnosis']=='Cancer (metastasis)']
        met_tp=sum(by_lesion[m,r['lesion']] for r in mets)
        assert tp == sum(by_lesion[m,r['lesion']] for r in paired)
        combined.append(dict(model=m,tp=tp,fn=len(paired)-tp,recall=tp/len(paired),fp=fp,fp_per_case=fp/len(pt),precision=tp/(tp+fp) if tp+fp else '',metastases_tp=met_tp,metastases_n=len(mets)))
    csvwrite(out/'comparison.csv',combined,combined[0].keys())
    print(combined)
if __name__=='__main__':main()

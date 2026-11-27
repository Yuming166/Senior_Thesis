"""Decide whether to retry once and export input-grounded feedback without target coordinates."""
import csv
from collections import defaultdict
from prepare import OUT, RETRY
def main():
    inputs=defaultdict(lambda:defaultdict(dict))
    with (OUT/'metrics.csv').open() as f:
        for record in csv.DictReader(f):
            case=record['lesion'].split('_')[0]
            inputs[case][record['method']][record['lesion']]=record
    rows=[]
    for case,methods in sorted(inputs.items()):
        for method in ('gpt','gpt-retry'):
            if method not in methods:continue
            statuses=[]
            for lesion,g in methods[method].items():
                val=float(g['contrast']);lo=float(methods['input'][lesion]['contrast']);ref=float(methods['reference'][lesion]['contrast'])
                if g['reference_stable']=='0':status='ungradable'
                elif g['grade']=='within_band':
                    lost = g['local_hit']=='0' and methods['input'][lesion]['local_hit']=='1' and methods['reference'][lesion]['local_hit']=='1'
                    status='localization_lost' if lost else 'within_band'
                elif g['grade']=='attenuated' and lo*ref>0 and abs(lo)>=5 and val/lo<0.8:status='input_supported_attenuation'
                else:status='manual_review'
                statuses.append(status)
            if 'input_supported_attenuation' in statuses:
                decision='retry' if method=='gpt' else 'hold_original'
            elif set(statuses)=={'within_band'}:decision='pass_contrast_check'
            else:decision='manual_review'
            if decision=='retry':(OUT/case/'feedback-prompt.txt').write_text(RETRY+'\n')
            rows.append(dict(case=case,method=method,contrast_decision=decision,status=' '.join(statuses)))
    with (OUT/'review.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    for row in rows:print(row)
if __name__=='__main__':main()

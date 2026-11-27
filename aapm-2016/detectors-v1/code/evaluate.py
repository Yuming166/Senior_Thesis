"""Score locked candidates with the original Astra/Sol one-to-one rule."""
import csv
import hashlib
import json
import sys
from pathlib import Path
import numpy as np
from candidates import components, csvwrite, root, tasks
sys.path.insert(0,str(root.parent/'blind-astra-v1/code'))
from score import match

def read(path):
    with path.open() as f:return list(csv.DictReader(f))

def main():
    refs = read(root.parent/'blind-astra-v1/results/reference.csv')
    cases = sorted(p.stem for p in (root/'ct').glob('*.nii'))
    stats, patients, lesion_rows = [], [], []
    for task in tasks:
        locked = root/'runs'/task/'candidates.csv'
        assert hashlib.sha256(locked.read_bytes()).hexdigest() == locked.with_suffix('.sha256').read_text().strip()
        cs = read(locked)
        found = match(cs, refs, None)
        hits = set(found.values())
        inverse = {v:k for k,v in found.items()}
        candidate_rows = [dict(c, matched_lesion=found.get(c['candidate'],'')) for c in cs]
        csvwrite(locked.with_name('scored.csv'),candidate_rows,[*read(locked)[0],'matched_lesion'] if cs else ['candidate','matched_lesion'])
        met = [g for g in refs if g['diagnosis']=='Cancer (metastasis)']
        counts = {'model':task,'tp':len(hits),'fn':len(refs)-len(hits),'fp':len(cs)-len(hits),'metastases_tp':sum(g['lesion'] in hits for g in met),'metastases_total':len(met)}
        stats.append(counts)
        for case in cases:
            ref = [g for g in refs if g['case']==case]
            predictions = [c for c in cs if c['case']==case]
            tp = sum(g['lesion'] in hits for g in ref)
            patients.append(dict(model=task,case=case,reference=len(ref),tp=tp,fn=len(ref)-tp,fp=len(predictions)-tp))
            image, components_map = components(case,task)
            z_positions = np.asarray(json.loads((root/'ct'/f'{case}.json').read_text())['z_mm'])
            for g in ref:
                k = int(np.abs(z_positions-float(g['z_mm'])).argmin())
                assert abs(z_positions[k]-float(g['z_mm'])) < 0.1
                x,y = round(float(g['x'])), round(float(g['y']))
                cover_id = int(components_map[x,y,k])
                lesion_rows.append(dict(model=task,case=case,lesion=g['lesion'],diagnosis=g['diagnosis'],detected=int(g['lesion'] in hits),candidate=inverse.get(g['lesion'],''),mask_covers_reference_center=int(cover_id!=0),cover_component=cover_id))
    results = root/'results'
    results.mkdir(exist_ok=True)
    for name, rows in [('summary',stats),('per_patient',patients),('per_lesion',lesion_rows)]:
        csvwrite(results/(name+'.csv'),rows,rows[0].keys())
    print(stats)
if __name__=='__main__':main()

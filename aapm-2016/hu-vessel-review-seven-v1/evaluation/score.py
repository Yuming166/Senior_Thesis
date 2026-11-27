"""Run the previous frozen case/lesion and component comparisons with the new held-out review."""
from pathlib import Path
import importlib.util

study=Path(__file__).resolve().parents[1]
prior=study.parent/'hu-toporeview-seven-v2'
engine=study.parent/'hu-postreview-seven-v1'
spec=importlib.util.spec_from_file_location('frozen_pair_endpoints',engine/'evaluation/score.py')
metrics=importlib.util.module_from_spec(spec)
spec.loader.exec_module(metrics)
metrics.study=study
metrics.out=study/'evaluation'
metrics.arms=('old','uniform','adaptive','review')
metrics.labels={'old':'旧保护','uniform':'统一新动作','adaptive':'上轮无血管提示','review':'加入独立血管提示'}
read=metrics.read
write=metrics.write

def tables(name):
    fixed=[r for r in read(metrics.prev/'cad/results'/name) if r['arm'] in ('old','uniform')]
    former=read(prior/'cad/results'/name)
    current=read(study/'cad/results'/name)
    assert {r['arm'] for r in former}=={r['arm'] for r in current}=={'review'}
    return fixed+[dict(r,arm='adaptive') for r in former]+current

def mask_path(case,arm,model):
    if arm=='adaptive':
        return prior/'cad/runs/review'/model/f'{case}.nii.gz'
    if arm=='review':
        return study/'cad/runs/review'/model/f'{case}.nii.gz'
    return metrics.prev/'cad/runs'/arm/model/f'{case}.nii.gz'
metrics.load_tables=tables
metrics.masks=mask_path
def localized(name,rows):
    for r in rows:
        if 'arm' in r:
            r['version']=metrics.labels[r['arm']]
    write(name,rows)
metrics.write=localized

if __name__=='__main__':
    metrics.results()
    metrics.component_analysis()

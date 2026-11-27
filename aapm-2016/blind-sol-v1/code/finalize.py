"""After completeness, lock the independent reads, register reference locations, and score."""
from pathlib import Path
import json,sys,subprocess
R=Path(__file__).resolve().parents[1]
def main():
    plan=json.loads((R/'admin/plan.json').read_text())
    missing=[p['id'] for p in plan if not (R/'raw'/(p['id']+'.json')).is_file()]
    if missing:raise SystemExit(f'Waiting for {len(missing)} packets. No reference was read.')
    if not (R/'locked/lock.json').exists():
        from read import restore
        for packet in plan:
            if not restore(packet):raise ValueError('Cannot recover original response '+packet['id'])
    for name in ('lock','reference','score','gallery'):
        subprocess.run([sys.executable,str(R/'code'/f'{name}.py')],cwd=R,check=True)
if __name__=='__main__':main()

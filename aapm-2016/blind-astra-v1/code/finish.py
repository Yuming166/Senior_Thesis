from pathlib import Path
import json,subprocess,sys
from read import R,restore
def main():
    plan=json.loads((R/'admin/plan.json').read_text())
    if not (R/'locked/lock.json').exists():
        for p in plan:
            if not restore(p):raise RuntimeError('Missing completed read '+p['id'])
        subprocess.run([sys.executable,str(R/'code/lock.py')],check=True)
    subprocess.run([sys.executable,str(R/'code/compare.py')],check=True)
if __name__=='__main__':main()

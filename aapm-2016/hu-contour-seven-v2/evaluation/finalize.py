import subprocess
import sys
import time
from pathlib import Path
base=Path(__file__).resolve().parent
root=base.parent
def wait_for(path):
    while not path.is_file():
        time.sleep(4)
wait_for(root/'generator/summary.json')
subprocess.run([sys.executable,'measure.py','hu'],cwd=base,check=True)
wait_for(root/'cad/results/verified.json')
subprocess.run([sys.executable,'measure.py','hits','alarms'],cwd=base,check=True)
subprocess.run([sys.executable,'present.py'],cwd=base,check=True)
print('Paired report and images produced.',flush=True)

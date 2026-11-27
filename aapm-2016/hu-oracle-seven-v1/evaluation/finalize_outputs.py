"""Run the independent summary once complete generator and detector manifests exist."""
import json
import subprocess
import sys
import time
from pathlib import Path

here=Path(__file__).resolve().parent
root=here.parent
def execute(*args):
    subprocess.run([sys.executable,*args],cwd=here,check=True)
while not (root/'generator/summary.json').is_file():
    time.sleep(5)
execute('paired_results.py','hu')
while not (root/'cad/results/scored_candidates.csv').is_file():
    time.sleep(5)
execute('paired_results.py')
execute('display.py')
execute('alarm_locations.py')
print('All paired, local, whole-volume and visual outputs written.',flush=True)

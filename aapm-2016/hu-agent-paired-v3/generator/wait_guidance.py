"""Start guided rendering after all baselines and complete frozen instructions exist."""
from pathlib import Path
import json
import os
import subprocess
import sys
import time

folder=Path(__file__).resolve().parent
cases=sorted(p.stem for p in (folder.parents[1]/'detectors-v1/ct').glob('L*.nii'))
guidance=folder.parent/'roles/guidance.json'
def ready():
    if not all((folder/f'{case}-baseline-qc.json').is_file() for case in cases):
        return False
    try:
        return set(json.loads(guidance.read_text())['cases'])==set(cases)
    except (OSError, KeyError, json.JSONDecodeError):
        return False

print('Waiting for complete baselines and guidance.json',flush=True)
while not ready():
    time.sleep(5)
subprocess.run([sys.executable,str(folder/'paired.py'),'guided'],check=True)
print('Completed all ten guided volumes',flush=True)

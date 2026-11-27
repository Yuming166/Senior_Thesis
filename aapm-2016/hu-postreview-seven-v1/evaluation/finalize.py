from pathlib import Path
import subprocess,sys,time
here=Path(__file__).resolve().parent
while not (here.parent/'cad/results/verified.json').is_file():time.sleep(4)
for script in ('score.py','report.py'):
    subprocess.run([sys.executable,script],cwd=here,check=True)
print('Locked review evaluation completed.',flush=True)

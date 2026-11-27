from pathlib import Path
import subprocess,sys,time
here=Path(__file__).resolve().parent
while not (here.parent/'cad/results/verified.json').is_file():
    time.sleep(3)
subprocess.run([sys.executable,'score.py'],cwd=here,check=True)
print('Paired case, localisation and background checks complete.',flush=True)

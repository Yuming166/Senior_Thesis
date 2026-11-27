import subprocess
import sys
import time
from pathlib import Path
out=Path(__file__).resolve().parent
while not (out.parent/'cad/results/verified.json').is_file():
    time.sleep(4)
for script in ('audit.py','background.py'):
    subprocess.run([sys.executable,str(out/script)],check=True)

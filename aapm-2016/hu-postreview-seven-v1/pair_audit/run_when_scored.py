import subprocess
import sys
import time
from pathlib import Path

out=Path(__file__).resolve().parent
def main():
    while not (out.parent/'cad/results/verified.json').is_file():
        time.sleep(5)
    subprocess.run([sys.executable,str(out/'audit.py')],check=True)
if __name__=='__main__':main()

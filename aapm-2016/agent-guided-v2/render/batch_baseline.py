from pathlib import Path
import subprocess,sys,time
p=Path(__file__).resolve().parents[1]
for alias in ['U1','U2','U3','U4']:
    path=p/'model_input'/f'{alias}.npz'
    limit=time.monotonic()+900
    while not path.exists():
        if time.monotonic()>limit:raise RuntimeError('Input timed out: '+alias)
        time.sleep(2)
    subprocess.run([sys.executable,str(p/'render/run.py'),'baseline','--case',alias,'--device','cuda:0'],check=True)

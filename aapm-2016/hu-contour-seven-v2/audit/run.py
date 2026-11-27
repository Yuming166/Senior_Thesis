from pathlib import Path
import subprocess,sys,time
here=Path(__file__).resolve().parent
def wait(path):
    while not path.is_file():time.sleep(2)
def do(script,*extra):
    subprocess.run([sys.executable,'-B',str(here/script),*extra],cwd=here,check=True)
wait(here.parent/'blind/decision_lock.json')
wait(here.parent/'cad/candidate_lock.json')
wait(here.parent/'cad/results/scored_candidates.csv')
do('independent.py','context')
do('masks.py')
wait(here.parent/'evaluation/配对背景区报警.csv')
wait(here.parent/'evaluation/全卷成分相对无引导及旧保护的变化.csv')
do('crosscheck.py')

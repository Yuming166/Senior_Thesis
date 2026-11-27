import time
from pathlib import Path
from common import STUDY
from audit import run
from common import official_masks,old
if __name__=='__main__':
    ready=STUDY/'blind/decoded_actions.json'
    deadline=time.monotonic()+4*3600
    while not ready.is_file():
        if time.monotonic()>deadline:
            raise TimeoutError('No decoded decisions within four hours')
        time.sleep(3)
    print('official centers',official_masks(),flush=True)
    print('old seeds',old(),flush=True)
    run()

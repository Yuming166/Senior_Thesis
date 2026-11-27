"""Run the published model for training-only mechanism inputs."""
import sys
from shared_common import cohorts,locate,protocol
from tcia_restore import run

if __name__=="__main__":
    protocol()
    names=tuple(sys.argv[1:])
    assert set(names)<=set(cohorts()["train"])
    run(names,{c:locate(c) for c in names})

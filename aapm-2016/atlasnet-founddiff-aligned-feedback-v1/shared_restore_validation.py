"""Apply the original input-only FoundDiff normalization to the locked validation cohort."""
import argparse
from shared_common import cohorts,locate,protocol
from tcia_restore import run

if __name__=="__main__":
    protocol()
    parser=argparse.ArgumentParser()
    parser.add_argument("cases",nargs="*")
    args=parser.parse_args()
    members=tuple(args.cases) or cohorts()["validation"]
    assert set(members)<=set(cohorts()["validation"])
    run(members,{c:locate(c) for c in members})

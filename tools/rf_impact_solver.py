"""Check first divergence and timing against three qualified Newton comparators."""
from pathlib import Path
import sys
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"scripts"),str(ROOT/"tools")]
from tools import rf_tail20 as bench
from robofidelity import deep21


def run(root,label,n,blocks,seed):
    bank=bench.test.bank
    with patch.object(bench,"tail20",deep21),patch.object(bench.test,"bank",lambda w,s,c:bank(w,s+seed,c)):
        bench.run(root,label,n,blocks,list(deep21.MODES))
    print("panel offset",seed,"source",bench.test.digest(__file__),flush=True)


if __name__=="__main__":run(Path(sys.argv[1]),sys.argv[2],*map(int,sys.argv[3:]))

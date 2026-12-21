"""Screen pinned Newton variants with the exact baseline trajectory harness."""
from pathlib import Path
import sys
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"scripts"),str(ROOT/"tools")]
from tools import rf_tail20 as bench
from robofidelity import rounded21 as line

if __name__=="__main__":
    root=Path(sys.argv[1])
    n,blocks,offset=map(int,sys.argv[3:6])
    bank=bench.test.bank
    with patch.object(bench,"tail20",line),patch.object(bench.test,"bank",lambda w,s,c:bank(w,s+offset,c)):
        bench.run(root,sys.argv[2],n,blocks,list(sys.argv[6:] or line.MODES))
    print("panel offset",offset,"driver",bench.test.digest(__file__))

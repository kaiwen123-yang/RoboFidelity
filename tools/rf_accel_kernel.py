"""Use the same state, trace, event and timing tests as the existing CUDA study."""
from pathlib import Path
import sys
from unittest.mock import patch
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT),str(ROOT/"scripts"),str(ROOT/"tools")]
from tools import rf_tail20 as bench
from robofidelity import accel_solver
from p08 import v3_fusion

if __name__=="__main__":
    root = Path(sys.argv[1])
    n,blocks = map(int,sys.argv[2:4])
    name = sys.argv[4]
    bank = bench.test.bank
    with patch.object(bench,"tail20",accel_solver), patch.object(bench.test,"bank",
            lambda width,seed,actions:bank(width,seed+97010,actions)):
        bench.run(root,name,n,blocks,list(accel_solver.MODES))
    print("source",bench.test.digest(__file__),bench.test.digest(v3_fusion.__file__))

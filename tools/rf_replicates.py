"""Fresh child processes for the prespecified first-update check. No job platform."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import os
import subprocess
import sys

METHODS = ("stock", "fixed", "order", "cone", "grad", "order_cone", "stock", "fixed")
SEEDS = tuple(range(8231, 8239))


def design():
    for i, seed in enumerate(SEEDS):
        counts = {}
        for solver in METHODS[i:] + METHODS[:i]:
            counts[solver] = counts.get(solver, 0) + 1
            yield solver, seed, counts[solver]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--concurrency", type=int, choices=range(1, 9), default=4)
    args = parser.parse_args()
    if os.getenv("CODEX_HOOK") != "0":
        raise ValueError("use independent research environment")
    args.out.mkdir(parents=True, exist_ok=False)

    def launch(job):
        solver, seed, replica = job
        name = f"{solver}-{seed}-{replica}"
        command = [sys.executable, "-B", "-u", str(Path(__file__).with_name("rf_train.py")),
                   "--solver", solver, "--seed", str(seed), "--updates", "1",
                   "--probe", "--output", str(args.out / name)]
        with (args.out / (name+".log")).open("xb") as stream:
            rc = subprocess.call(command, stdout=stream, stderr=subprocess.STDOUT)
        print(name, rc, flush=True)
        return rc

    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        codes = list(pool.map(launch, design()))
    if any(codes):
        raise SystemExit("incomplete first-update matrix")


if __name__ == "__main__":
    main()

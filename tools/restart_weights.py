"""Fetch the two pinned 8013 coupled actors for the restart crossover.

Prefer already verified checkpoints or local release archives. Process retrieved
tar files in memory, without extracting paths or deserializing model data.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
from pathlib import Path
import tarfile
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/v3_long"
OUT = ROOT / "local/restart"


def check(data, expected):
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"SHA-256 mismatch, expected {expected}")


def prepare(job, tar_dir):
    label = job["train"]
    if label not in {"stock", "fixed"}:
        raise ValueError(label)
    target = OUT / (label + ".pt")
    if target.exists():
        check(target.read_bytes(), job["checkpoint_sha256"])
        return f"Verified cached {target.name}"
    url = job["url"]
    if not url.startswith("https://github.com/kaiwen123-yang/MCP-RL/releases/download/"):
        raise ValueError("Unexpected archive source")
    filename = url.rsplit("/", 1)[1]
    local = tar_dir / filename
    if local.is_file():
        archive = local.read_bytes()
    else:
        with urlopen(url, timeout=60) as response:
            archive = response.read(40 * 1024 * 1024)
    check(archive, job["archive_sha256"])
    with tarfile.open(fileobj=io.BytesIO(archive), mode="r:") as package:
        matches = [m for m in package if m.isfile()
                   and m.name.endswith("-coupled-8013/update-000512.pt")]
        if len(matches) != 1:
            raise ValueError(f"Expected one matching checkpoint in {filename}")
        data = package.extractfile(matches[0]).read()
    check(data, job["checkpoint_sha256"])
    with target.open("xb") as file:
        file.write(data)
    check(target.read_bytes(), job["checkpoint_sha256"])
    return f"Verified {filename} and {target.name} ({len(data)} bytes)"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tar-dir", type=Path, default=OUT)
    args = parser.parse_args()
    plan = json.loads((DATA / "control/restart_diagnostic.json").read_bytes())["proposed_only"]
    if (plan["arm"], plan["seed"], plan["update"]) != ("coupled", 8013, 512):
        raise ValueError("Unexpected restart evaluation")
    OUT.mkdir(exist_ok=True, parents=True)
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(prepare, job, args.tar_dir) for job in plan["jobs"]]
        for result in futures:
            print(result.result(), flush=True)


if __name__ == "__main__":
    main()

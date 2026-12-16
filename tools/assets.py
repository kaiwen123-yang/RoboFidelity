"""Verify a pinned bundle in memory or install its exact members into assets/.
No download unless --download is given. Do not follow links or overwrite inputs.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = json.loads((ROOT / "data/bundles.json").read_bytes())
FOLDERS = {"go2-inputs.zip": "go2", "learning-panels.zip": "panels"}


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def check(data: bytes, name: str, expected: list) -> None:
    if len(data) != expected[0] or digest(data) != expected[1]:
        raise ValueError(f"Size or SHA-256 mismatch: {name}")


def inspect(data: bytes, filename: str, install: bool = False) -> None:
    bundle = MANIFEST["bundles"][filename]
    check(data, filename, [bundle["size"], bundle["sha256"]])
    members = bundle["members"]
    output = ROOT / "assets" / FOLDERS[filename]
    if install:
        if output.parent.is_symlink() or output.parent.resolve() != ROOT / "assets":
            raise ValueError("Unexpected assets path")
        if output.exists() or output.is_symlink():
            verify_installed(filename)
            return
        output.parent.mkdir(exist_ok=True)
    with ZipFile(io.BytesIO(data)) as z, TemporaryDirectory(
        dir=output.parent if install else None
    ) as tmp:
        if sorted(z.namelist()) != sorted(members):
            raise ValueError("Unexpected archive members")
        stage = Path(tmp) / "verified"
        for member, expected in members.items():
            path = stage / member
            if not path.resolve().is_relative_to(stage.resolve()) or "\\" in member or ":" in member:
                raise ValueError(f"Invalid path: {member}")
            blob = z.read(member)
            check(blob, member, expected)
            if install:
                path.parent.mkdir(exist_ok=True, parents=True)
                with path.open("xb") as fp:
                    fp.write(blob)
        if install:
            stage.rename(output)
    print("installed" if install else "verified", filename, len(members), "members")


def verify_installed(filename: str) -> None:
    base = ROOT / "assets" / FOLDERS[filename]
    if base.resolve() != base or base.is_symlink():
        raise ValueError("Unexpected bundle root")
    for member, expected in MANIFEST["bundles"][filename]["members"].items():
        path = base / member
        if path.resolve() != path or not path.is_file():
            raise ValueError(f"Missing or unexpected asset: {member}")
        check(path.read_bytes(), member, expected)
    print("verified installed", filename)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    src = parser.add_mutually_exclusive_group()
    src.add_argument("--download", action="store_true")
    src.add_argument("--from-dir", type=Path, help="Directory with existing Release ZIP files")
    parser.add_argument("--install", action="store_true", help="Extract only after verification")
    parser.add_argument("--only", choices=("go2", "panels"))
    args = parser.parse_args()
    for filename, dest in FOLDERS.items():
        if args.only and args.only != dest:
            continue
        if args.download and args.install and (ROOT / "assets" / dest).exists():
            verify_installed(filename)
            continue
        if args.download:
            url = (f"https://github.com/{MANIFEST['repository']}/releases/download/"
                   f"{MANIFEST['release']}/{filename}")
            with urlopen(url, timeout=90) as response:
                data = response.read(MANIFEST["bundles"][filename]["size"] + 1)
        elif args.from_dir:
            data = (args.from_dir / filename).read_bytes()
        else:
            verify_installed(filename)
            continue
        inspect(data, filename, args.install)


if __name__ == "__main__":
    main()

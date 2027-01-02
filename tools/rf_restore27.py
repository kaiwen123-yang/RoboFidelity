"""Locate or restore one project checkpoint without touching live deployments or overwriting files."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import zipfile

HERE = Path(__file__).resolve().parents[1]/"data/review27"


def read(path):
    return json.loads(path.read_bytes())


def digest(b):
    return hashlib.sha256(b).hexdigest()


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def resolve(key):
    p = PurePosixPath(key)
    check(key == p.as_posix() and not p.is_absolute() and not set(p.parts) & {".", ".."} and
          ":" not in key and "\\" not in key and p.suffix == ".pt", "use an indexed relative .pt path")
    # Additional signed batches each have their own map. The media staging copies are not checkpoints.
    for path in sorted([*HERE.glob("*-clean.json"),
                        *HERE.with_name("review02").glob("pilots-clean.json")]):
        bank=read(path)
        if key not in bank["files"]:
            continue
        retained,n,h=bank["files"][key]
        proof=bank["proof"][p.parts[0]]
        target=PurePosixPath(retained)
        check(target.parts[0]==p.parts[0] and not set(target.parts)&{".",".."} and ":" not in retained
              and "\\" not in retained and retained not in bank["files"] and target.suffix==".pt"
              and proof["name"]==p.parts[0]+"-"+proof["plan"][:12]+".zip","invalid alias")
        return dict(tag=proof["tag"],archive=proof["name"],archive_sha256=proof["sha256"],
                    member="/".join(p.parts[1:]),retained=retained,size=n,sha256=h)
    retained = None
    for name in ("duplicates", "replicas"):
        bank = read(HERE/(name+".json"))
        if key not in bank["files"]:
            continue
        row = bank["files"][key]
        retained, n, h = row[:3]
        if name == "duplicates":
            proof = bank["proof"][p.parts[0]]
            return dict(tag="rf-dev26-20261226", archive=proof["name"], archive_sha256=proof["sha256"],
                        member="/".join(p.parts[1:]), retained=retained, size=n, sha256=h)
        if row[3].endswith(".zip"):
            _, archive, dh = bank["proof"][row[3]]
            return dict(tag="rf-next22-20261222", archive=archive, archive_sha256=dh,
                        member="/".join(p.parts[1:]), retained=retained, size=n, sha256=h)
    meta = read(HERE/"supplement.json")
    plan = (HERE/"pilots.json").read_bytes().replace(b"\r\n", b"\n")
    check(digest(plan) == meta["plan"], "supplement index")
    for hash_, obj in json.loads(plan)["objects"].items():
        if key in obj["paths"]:
            item = meta["assets"][p.parts[0]]
            if retained:
                check(retained in obj["paths"] and h == hash_ and n == obj["size"], "restoration alias")
            return dict(tag=item["tag"], archive=item["name"], archive_sha256=item["sha256"],
                        member="objects/"+hash_+".pt", retained=retained or key, size=obj["size"], sha256=hash_)
    raise KeyError(key)


def content(info, source, package):
    check((source is None) != (package is None), "choose a single source")
    if source is not None:
        base = source.resolve()
        path = base/info["retained"]
        check(path.resolve().is_relative_to(base) and path.is_file(), "unexpected retained path")
        raw = path.read_bytes()
    else:
        with package.open("rb") as f:
            check(hashlib.file_digest(f, "sha256").hexdigest() == info["archive_sha256"], "archive hash")
            f.seek(0)
            with zipfile.ZipFile(f) as z:
                member = info["member"]
                check(z.namelist().count(member) == 1 and z.getinfo(member).file_size == info["size"],
                      "archive member")
                raw = z.read(member)
    check(len(raw) == info["size"] and digest(raw) == info["sha256"], "checkpoint identity")
    return raw


def restore(info, dest, source=None, package=None):
    check(dest.suffix == ".pt" and not dest.is_symlink(), "use a new .pt file")
    raw = content(info, source, package)
    # An existing path (including a symlink) must never be reused as a destination.
    with dest.open("xb") as f:
        f.write(raw)
    check(digest(dest.read_bytes()) == info["sha256"], "written checkpoint verification")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original")
    parser.add_argument("--output", type=Path)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--source", type=Path, help="site project root with the retained copy")
    group.add_argument("--package", type=Path, help="local release zip")
    args = parser.parse_args()
    spec = resolve(args.original)
    print(json.dumps(spec, indent=2))
    if args.output:
        restore(spec, args.output, args.source, args.package)
    elif args.source or args.package:
        content(spec, args.source, args.package)
        print("source verified without writing a file")

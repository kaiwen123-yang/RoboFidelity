"""Read every reachable Git object and index GitHub assets without duplicating archives."""
from collections import Counter
from pathlib import Path
import argparse
import hashlib
import json
import subprocess


def call(*args):
    return subprocess.check_output(args)


def history(rev):
    objects = call("git", "rev-list", "--objects", rev).splitlines()
    ids = [line.split(b" ", 1)[0] for line in objects]
    sizes, counts = Counter(), Counter()
    data = subprocess.run(["git", "cat-file", "--batch"], input=b"\n".join(ids)+b"\n",
                          stdout=subprocess.PIPE, check=True).stdout
    start = 0
    for obj in ids:
        split = data.index(b"\n", start)
        name, kind, size = data[start:split].split()
        payload = data[split+1:split+1+int(size)]
        if name != obj or hashlib.sha1(kind+b" "+size+b"\x00"+payload).hexdigest().encode() != name:
            raise ValueError("object mismatch")
        counts[kind.decode()] += 1
        sizes[kind.decode()] += int(size)
        start = split+2+int(size)
    files = call("git", "ls-tree", "-r", "-z", "--name-only", rev).decode().rstrip("\x00").split("\x00")
    return dict(base=rev, objects=counts, bytes=sizes, files=len(files),
                roots=Counter(k.split("/")[0] for k in files),
                video_paths=[f for f in files if Path(f).suffix.lower() in {".mp4",".webm",".mkv",".mov",".avi",".gif"}])


def published():
    info = json.loads(call("gh", "api", "--paginate", "--slurp", "repos/kaiwen123-yang/RoboFidelity/releases"))
    inventory = {}
    for page in info:
        for release in page:
            for a in release["assets"]:
                if a["state"] != "uploaded" or not a["digest"].startswith("sha256:"):
                    raise ValueError(a["name"])
                inventory[str(a["id"])] = dict(tag=release["tag_name"], name=a["name"], bytes=a["size"],
                                                sha256=a["digest"][7:])
    return inventory


def local(assets):
    sizes = {a["bytes"] for a in assets.values()}
    found = set()
    for p in Path("local").rglob("*"):
        if p.is_file() and p.stat().st_size in sizes:
            with p.open("rb") as f:
                found.add(hashlib.file_digest(f, "sha256").hexdigest())
    return sorted(int(k) for k, a in assets.items() if a["sha256"] in found)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("rev")
    cli.add_argument("dest", type=Path)
    args = cli.parse_args()
    info = history(call("git", "rev-parse", args.rev).strip().decode())
    assets = published()
    matches = local(assets)
    print(info, len(assets), sum(a["bytes"] for a in assets.values()), len(matches))
    args.dest.parent.mkdir(exist_ok=True, parents=True)
    args.dest.write_text(json.dumps(dict(git=info, assets=assets, local_verified=matches),
                                    sort_keys=True, indent=2)+"\n", encoding="utf8")

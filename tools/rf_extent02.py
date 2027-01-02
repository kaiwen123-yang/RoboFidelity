"""One read-only confirmation of retained D54 snapshot names and byte content. No file changes."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import sys
from collections import Counter


def check(value,reason):
    if not value:
        raise ValueError(reason)


def read(path):
    return json.loads(path.read_bytes())


def verify(base):
    base=base.resolve()
    ledger=read(base/"audit02/cow02-inputs.json")
    result=read(base/"audit02/cow02.json")
    groups=ledger["inputs"]
    stamp=hashlib.sha256(json.dumps(groups,sort_keys=True,separators=(",",":")).encode()).hexdigest()
    check(stamp==ledger["group_sha256"]==result["group_sha256"] and len(groups)==result["groups"],
          "byte group index")
    checked=set()
    inodes=set()
    by_batch=Counter()
    for h,n,members in groups:
        check(len(members)>1 and re.fullmatch("[0-9a-f]{64}",h) and n>0,"nontrivial equal length")
        for k in members:
            match=re.fullmatch(r"([a-z]+(?:28|29|30))/runs/[a-z0-9-]+/workers/(23190[234][0-9])/"
                               r"update-(000064|000128|000192|000256|000320|000384|000448|000512)\.pt",k)
            check(match and k not in checked and match.group(1) in result["records"],"retained path")
            checked.add(k)
            by_batch[match.group(1)]+=1
            f=base/k
            check(f.resolve()==f and f.is_file() and f.is_relative_to(base),"noncanonical regular file")
            st=f.stat()
            check(st.st_nlink==1 and st.st_size==n and (st.st_dev,st.st_ino) not in inodes,"private inode")
            inodes.add((st.st_dev,st.st_ino))
            with f.open("rb") as buf:
                check(hashlib.file_digest(buf,"sha256").hexdigest()==h,"snapshot bytes")
    check(dict(by_batch)==result["by_batch"] and len(checked)==result["files"],"coverage")
    return dict(group_sha256=stamp,checked=len(checked),groups=len(groups),distinct_inodes=len(inodes))


if __name__=="__main__":
    print(json.dumps(verify(Path(sys.argv[1])),sort_keys=True))

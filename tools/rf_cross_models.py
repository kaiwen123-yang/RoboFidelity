"""Rebuild the two headless Menagerie fixtures at a pinned upstream revision."""
import concurrent.futures
import hashlib
import json
from pathlib import Path
import subprocess
import xml.etree.ElementTree as ET

REV="a1fdbbd299fac0ac63c22b273f7eda270aed728b"
MODEL_FILES={
    "unitree_g1":("g1_mjx.xml","scene_mjx.xml"),
    "franka_emika_panda":("mjx_panda.xml","mjx_scene.xml","mjx_single_cube.xml"),
}
OUT=Path(__file__).resolve().parents[1]/"data/cross22/models"


def fetch(key):
    return subprocess.check_output(["gh","api",f"repos/google-deepmind/mujoco_menagerie/contents/{key}?ref={REV}",
                                    "-H","Accept: application/vnd.github.raw+json"])


def reduced(source,robot):
    doc=ET.fromstring(source)
    meshes=0
    for parent in doc.iter():
        for e in list(parent):
            if e.tag=="geom" and e.get("mesh"):
                assert e.get("class")=="visual" or (robot=="franka_emika_panda" and e.get("class")=="collision")
                assert not set(e.attrib)&{"conaffinity","contype","name"}
                parent.remove(e)
                meshes+=1
            elif e.tag=="mesh" and e.get("file"):
                parent.remove(e)
    if robot=="franka_emika_panda":
        coll=doc.find(".//default[@class='collision']/geom")
        assert coll.get("conaffinity")==coll.get("contype")=="0"
    else:
        assert doc.find(".//default[@class='g1']/geom").get("contype")=="0"
    assert meshes>0 and not doc.findall(".//geom[@mesh]")
    doc.insert(0,ET.Comment(" RoboFidelity headless derivative. Inactive meshes omitted. See manifest and LICENSE. "))
    ET.indent(doc)
    return ET.tostring(doc,encoding="utf-8")+b"\n"


def main():
    names=[k+"/"+n for k,v in MODEL_FILES.items()for n in (*v,"LICENSE")]
    with concurrent.futures.ThreadPoolExecutor(5) as pool:
        data=dict(zip(names,pool.map(fetch,names)))
    report=dict(repository="google-deepmind/mujoco_menagerie",commit=REV,files={})
    for k,b in data.items():
        robot,n=k.split("/")
        after=reduced(b,robot) if n==MODEL_FILES[robot][0] else b
        f=OUT/k
        f.parent.mkdir(exist_ok=True,parents=True)
        if f.exists():assert f.read_bytes()==after
        else:f.write_bytes(after)
        report["files"][k]=dict(source=hashlib.sha256(b).hexdigest(),local=hashlib.sha256(after).hexdigest())
    (OUT/"manifest.json").write_text(json.dumps(report,sort_keys=True,indent=2)+"\n",encoding="utf8",newline="\n")


if __name__=="__main__":
    if not __debug__:raise ValueError("checks required")
    main()

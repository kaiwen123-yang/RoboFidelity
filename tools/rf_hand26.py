"""Build the headless development hand from Google DeepMind's pinned MuJoCo Playground XML."""
import hashlib
import json
from pathlib import Path
import subprocess
import xml.etree.ElementTree as ET

ROOT=Path(__file__).resolve().parents[1]
OUTPUT=ROOT/"data/hand26"
SOURCE="google-deepmind/mujoco_playground"
REV="f295d3dd9d63c4f32fa79abc0a7e11e0da05c0a4"
PREFIX="rss2025/mujoco_playground/_src/manipulation/leap_hand/xmls/"
XML=("leap_rh_mjx.xml","reorientation_cube.xml","scene_mjx_cube.xml")


def reduce_xml(data):
    root=ET.fromstring(data)
    visual=root.find(".//default[@class='visual']/geom")
    if visual is not None:
        assert all(visual.get(k)=="0" for k in ("contype","conaffinity","density"))
    removed=[]
    for parent in list(root.iter()):
        for node in list(parent):
            if node.tag=="geom" and node.get("mesh"):
                assert (node.get("class")=="visual" and visual is not None and
                        not any(k in node.attrib for k in ("mass","contype","conaffinity","density"))) or \
                       all(node.get(k)=="0" for k in ("contype","conaffinity","density"))
                removed.append(node.get("name",node.get("mesh")))
                parent.remove(node)
            elif node.tag in ("mesh","texture"):
                parent.remove(node)
            elif node.tag=="material":
                node.attrib.pop("texture",None)
    assert removed and not root.findall(".//geom[@mesh]")
    root.insert(0,ET.Comment(" Modified by RoboFidelity. Visual meshes and textures omitted for headless physics. See manifest.json and LICENSE. "))
    ET.indent(root)
    return ET.tostring(root,encoding="utf-8")+b"\n",removed


def fetch(filename):
    path=PREFIX+filename if filename in XML else filename
    return subprocess.check_output(["gh","api",f"repos/{SOURCE}/contents/{path}?ref={REV}",
                                    "-H","Accept: application/vnd.github.raw+json"])


def build(reader=fetch):
    OUTPUT.mkdir(parents=True,exist_ok=True)
    records={}
    for file in (*XML,"LICENSE"):
        raw=reader(file)
        content,removed=reduce_xml(raw) if file in XML else (raw,[])
        dst=OUTPUT/file
        if dst.exists():
            assert dst.read_bytes()==content
        else:
            dst.write_bytes(content)
        records[file]=dict(source=hashlib.sha256(raw).hexdigest(),
                           local=hashlib.sha256(content).hexdigest(),removed_visual=removed)
    info=dict(source=SOURCE,revision=REV,prefix=PREFIX,files=records,scope="Headless native development only")
    (OUTPUT/"manifest.json").write_text(json.dumps(info,indent=2,sort_keys=True)+"\n",encoding="utf8",newline="\n")


if __name__=="__main__":
    if not __debug__:
        raise ValueError("assertions required")
    build()

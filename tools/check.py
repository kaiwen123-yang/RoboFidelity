"""Offline, read-only repository checks. No SSH, downloads, Torch, GPU or simulation."""
from __future__ import annotations
import ast
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
from urllib.parse import unquote

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads((ROOT/path).read_bytes())


def run(*args):
    p = subprocess.run([sys.executable, "-B", *args], cwd=ROOT, capture_output=True, text=True,
                       encoding="utf-8", errors="replace")
    if p.returncode:
        raise RuntimeError(f"{args}\n{p.stdout}\n{p.stderr}")
    print("PASS", " ".join(args))
    return p.stdout


def verify():
    if not __debug__:
        raise RuntimeError("Assertions required. Do not use -O.")
    src = read("data/sources.json")
    originals = src["originals"]
    for file, row in originals.items():
        content = (ROOT/file).read_bytes()
        if "git_blob" in row:
            assert row["commit"] in (src["frozen"], src["evidence"])
            oid = hashlib.sha1(b"blob %d\0" % len(content) + content).hexdigest()
            assert oid == row["git_blob"], f"Source drift: {file}"
        if "git_blob" in row or file.endswith((".json",".txt",".html")):
            assert hashlib.sha256(content).hexdigest() == row["sha256"], file
        if file.endswith(".json"):
            json.loads(content)
    assert len([f for f in originals if f.startswith("scripts/p08/v3_")])==29
    for dir_ in ("robofidelity", "tools", "tests", "studies", "scripts"):
        for path in (ROOT/dir_).rglob("*.py"):
            ast.parse(path.read_bytes(), filename=str(path))
    plan=read("config/rf_study.json")
    assert plan["references"]["campaign"]==src["frozen"] and plan["references"]["audit"]==src["evidence"]
    assert [x["id"] for x in plan["stages"]]==[f"RF-{i:02d}" for i in range(1,7)]
    assert set(plan["stages"][0]["variants"])==set("ABCDEFGH")
    x=plan["go2"]
    assert x["rollout"]*x["worlds_per_policy"]==x["decisions_per_update"]
    assert x["epochs"]*x["decisions_per_update"]==x["adam_steps_per_update"]*x["minibatch"]
    print("PASS frozen sources, experiment design and syntax")
    run("scripts/p08/v3_results_test.py")
    original=json.loads(run("scripts/p08/v3_paper_check.py"))
    second=json.loads(run("studies/v3/audit_records.py"))
    saved=read("studies/v3/independent_counts.json")
    assert all(saved[k]==v for k,v in second.items())
    assert original["steady_gain"]==second["gains"]["F/native"]["steady_rate"]
    assert second["pair_coverage"]["both"]["edges"]==105
    assert saved["raw"]["raw_logs"]==3072
    print("short-test rate ratios:",original["steady_gain"],original["inclusive_gain"])
    run("studies/v3/verify_local.py")
    sustained=json.loads(run("tools/long_results.py"))
    inherited=plan["inherited_long_run"]
    assert inherited["new_experiment_credit"] is False and inherited["paired_seed"]==8013
    assert sustained==read(inherited["summary"])
    assert sustained[inherited["stage"]]["matched_checkpoint_pairs"]==len(inherited["paired_arms"])*inherited["paired_snapshots_per_arm"]
    assert sustained[inherited["baseline"]]["policies"]==len(inherited["paired_arms"])
    assert sustained[inherited["matched_four_stage"]]["policies"]==len(inherited["paired_arms"])
    run("tools/long_plot.py")
    print("PASS matched 512-update logs, linked CPU checkpoint evidence, tables and figure")
    panel_path=ROOT/"data/v3_long/panel-coupled-now.json"
    panel=read(panel_path)
    receipt=read("data/v3_long/panel-coupled-now.audit.json")["receipt"]
    assert hashlib.sha256(panel_path.read_bytes()).hexdigest()==receipt["result"]
    assert panel["source"]==receipt["source"]==src["frozen"] and panel["executions"]==1
    assert (panel["arm"],panel["panel"],panel["seed"])==("coupled","now",8013)
    assert (panel["scores"]["reference"]["strict"],panel["scores"]["reference"]["stops"]["n"])==(303,320)
    for label,stage in (("reference","reference"),("F","long-F"),("A","long-A")):
        row=next(x for x in read("data/v3_long/"+stage+".json")["records"] if (x["seed"],x["arm"])==(8013,"coupled"))
        assert panel["bindings"][label]=={"actor_source":"reference","checkpoint":row["final_sha"]}
    run("studies/adaptive/verify.py")
    bundles=read("data/bundles.json")["bundles"]
    for tag,filename in [('v1','pilot'),('sync','aligned'),('check','peak')]:
        digest=bundles['learning-panels.zip']['members'][f'sensitivity_{tag}.npz'][1]
        assert digest==read(f'studies/adaptive/{filename}.json')['data_hash']
    weights=read("results/terrain_memory/p08/acceleration_v2/weights.json")
    for name,record in weights.items():
        assert bundles['go2-inputs.zip']['members'][f'review2/{name}.pt'][1]==record['sha256']
    r=read("data/selection_replay.json")
    assert sum(r["global_target_slot_histogram"].values())==r["steps"]==320
    assert r['paired_global_changes']==179 and r['paired_global_tier_flips']==234
    assert r['private_identity_disagreements']==r['paired_private_changes']==0
    assert r['missed_swap_events']==r['global_missed_swap_events']==[1,1]
    run("-m","unittest","discover","-s","tests","-q")
    print("PASS stored selection evidence; use budget_replay.py --check to recompute it")
    links=0
    docs=[ROOT/n for n in ('README.md','AGENTS.md','NOTICE.md')]
    for d in ('docs','studies','results','data','scripts','config','logs'):
        docs.extend(p for p in (ROOT/d).rglob('*') if p.suffix in ('.md','.html'))
    for p in docs:
        s=p.read_text(encoding="utf-8-sig")
        assert "\ufffd" not in s and "\x00" not in s,p
        for dest in re.findall(r'\]\(([^)\s]+)\)|href="([^"]+)"', s):
            href=dest[0] or dest[1]
            if re.match(r'^(https?://|mailto:|#|data:)',href):continue
            target=(p.parent/unquote(href.split('#')[0])).resolve()
            assert target.is_relative_to(ROOT) and target.exists(),f"{p} -> {href}"
            links+=1
    print("PASS",links,"local documentation links")


if __name__ == "__main__":
    verify()

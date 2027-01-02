"""Tests for read-only checks on a moving deployment and incomplete E12 prefixes."""
from __future__ import annotations

from pathlib import Path
import hashlib
import json
import tempfile
import unittest

from tools import rf_roundaudit02 as site,rf_rosterread02 as study
from tools.rf_pool import write


class Evidence(unittest.TestCase):
    def test_do_not_count_superseded_or_conditional_jobs_twice(self):
        cfg=site.read(site.ROOT/"config/acceleration.json")["current"]
        names=[k for k in cfg["keep_queues"] if k.endswith("02")]
        regs={k:site.read(site.ROOT/f"data/review02/{k}.json") for k in names}
        counts=site.workload(names,regs)
        self.assertFalse(set(names)&set(cfg["withdrawn_20270102"]))
        self.assertEqual(counts,dict(native_512=1008,native_32=1728,crossed_parents_and_ages=144,
                                     gpu_24_policy_workloads=62,gpu_exams=496))
        self.assertEqual(sum(x["task_count"] for x in regs.values()),4377)
        regs["roster02"]["jobs"].pop("V24-u512")
        with self.assertRaisesRegex(ValueError,"exam coverage"):
            site.workload(names,regs)

    def test_never_confirm_one_shot_or_skipped_exams(self):
        def exams(n):
            return {s:dict(panels=dict(straight=272,lag30=272,now=272),strict=816,
                        fall=11 if i<n else 12,joint_limit=0,nonfinite=0,qualified=i<n,warnings=0)
                    for i,s in enumerate(study.study.NEW[1])}
        first,second=exams(7),exams(4)
        self.assertEqual(study.accepted({64:first})[0][0]["confirmed"],0)
        hist,confirmed=study.accepted({64:first,128:second,192:exams(0),256:exams(10)})
        self.assertEqual([v["confirmed"] for v in hist],[0,4,4,4])
        self.assertEqual(len(confirmed),4)
        self.assertEqual(hist[2]["retained"],0)
        with self.assertRaisesRegex(ValueError,"prefix"):
            study.accepted({64:first,192:second})
        first.pop(next(iter(first)))
        with self.assertRaisesRegex(ValueError,"cohort"):
            study.accepted({64:first})

    def test_active_program_bytes_and_commands(self):
        with tempfile.TemporaryDirectory() as root:
            d=(Path(root)/"sample").resolve()
            (d/"repo").mkdir(parents=True)
            (d/"source").write_text("commit")
            file=d/"repo/task.py"
            file.write_text("def ok():return True")
            pins={"task.py":site.sha(file)}
            job=dict(kind="probe",cpu=True)
            expected=dict(source="commit",cpu_capacity=1,gpu_after=["other","==","x"],module="lab",
                       wrappers={},order=["one"],jobs={"one":job},
                       pins_sha256=hashlib.sha256(json.dumps(pins,sort_keys=True).encode()).hexdigest())
            plan=dict(root=str(d),repo=str(d/"repo"),strict_edges=True,isolated_logs=True,deadline=None,
                      capacity=dict(gpu=1,judge=1,cores=1),wrappers={},gpu_after=expected["gpu_after"],
                      module="lab",pins=pins,tasks=[site.driver.task("one",job)])
            write(d/"plan.json",plan)
            self.assertEqual(site.check_plan(d,expected),1)
            file.write_text("def ok():return False")
            with self.assertRaisesRegex(ValueError,"source mismatch"):
                site.check_plan(d,expected)
            plan["tasks"][0]["run"].append("other")
            write(d/"plan.json",plan)
            with self.assertRaisesRegex(ValueError,"command drift"):
                site.check_plan(d,expected)

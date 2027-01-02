from pathlib import Path
import builtins
import symtable
import tempfile
import unittest
from tools import rf_delivery02 as d


def arm(t,strict=18238,falls=3019,n=6,init="v",accepted=True):
    return dict(available=True,accepted=accepted,work=d.WORK,initial=init,proof={"aligned_rows":"common"},
                counts=dict(strict=strict,fall=falls,nonfinite=0,joint_limit=0),n=n,t6=t,
                online=t,cold=t,validated=t)


class DeliveryTest(unittest.TestCase):
    def test_hard_limits(self):
        ref=arm(10000.)
        self.assertTrue(d.qualified(ref,arm(3500.,17778))["ok"])
        self.assertIn("strict",d.qualified(ref,arm(3000.,17777))["failed"])
        self.assertIn("falls",d.qualified(ref,arm(3000.,falls=3020))["failed"])
        self.assertFalse(d.qualified(ref,arm(None,n=5))["ok"])
        self.assertFalse(d.qualified(ref,arm(3000.,init="different"))["ok"])
        self.assertFalse(d.qualified(ref,arm(3000.,accepted=False))["ok"])
        bad=arm(3000.)
        bad["counts"]["joint_limit"]=1
        self.assertFalse(d.qualified(ref,bad)["ok"])

    def test_different_clocks_and_benchmarks(self):
        x={k:arm(t) for k,t in zip(d.BASELINE,[40000.,10000.,7000.],strict=True)}
        x.update({"fixed02/rowcone":arm(5000.),"new":dict(arm(3800.),cold=4100.,validated=4300.),
                  "short":arm(3100.,17768,3017,9),"not-run":dict(available=False)})
        r=d.totals(x)
        self.assertTrue(r["complete_baselines"])
        self.assertIsNone(r["formal_speedup"])
        for t in r["screens"].values():
            self.assertEqual(t["best_fixed"],"fixed02/rowcone")
            self.assertNotIn("short",t["methods"])
        on=r["screens"]["online"]["methods"]["new"]
        self.assertTrue(on["tenfold"] and on["at_least_15pct"])
        self.assertAlmostEqual(on["vs_B1"],10000/3800)
        self.assertFalse(r["screens"]["cold"]["methods"]["new"]["tenfold"])
        self.assertFalse(r["screens"]["validated"]["methods"]["new"]["at_least_15pct"])
        x[d.BASELINE[1]]["proof"]={"aligned_rows":"different"}
        self.assertNotIn("screens",d.totals(x))
        del x[d.BASELINE[2]]
        self.assertEqual(d.totals(x)["missing"],[d.BASELINE[2]])

    def test_no_delivery_no_speed(self):
        x={k:arm(None,n=4) for k in d.BASELINE}
        x["new"]=arm(3000.,n=9)
        self.assertNotIn("screens",d.totals(x))

    def test_postprocessing_only(self):
        jobs=d.design({k:"test" for k in d.SOURCES})
        self.assertTrue(all(row["cpu"] for row in jobs.values()))
        self.assertEqual(jobs["report"]["after"],list(jobs)[:-1])
        for k in d.SOURCES:
            self.assertIn(k,jobs["read-"+k]["hold"][0])

    def test_merge_real_receipt_files_after_last_source(self):
        """Exercise the batch entry point, including the path that reads upstream receipts."""
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            jobs=d.design({name:str(i) for i,name in enumerate(d.SOURCES)})
            d.write(root/"plan.json",dict(jobs=jobs))
            elapsed=dict(zip(d.BASELINE,(40000.,10000.,7000.),strict=True))
            for key in jobs["report"]["after"]:
                j=jobs[key]
                d.write(root/f"state/{key}.json",dict(state="done"))
                methods={k:arm(v) for k,v in elapsed.items() if k.startswith(j["batch"]+"/")}
                d.write(root/f"receipts/{key}.json",dict(id=key,job=j,plan=d.sha(root/"plan.json"),
                    eligible=True,methods=methods,fp=j["fingerprint"]))
            folder=root/"runs/report"
            result=d.measure(root,folder,jobs["report"])
            self.assertEqual(d.read(folder/"comparison.json"),result)
            self.assertTrue(result["eligible"])
            self.assertEqual(set(result["inputs"]),set(d.SOURCES))
            self.assertEqual(result["summary"]["screens"]["cold"]["best_fixed"],d.BASELINE[2])
            self.assertIsNone(result["formal_speedup"])
            d.write(root/"state/read-single02.json",dict(state="failed"))
            partial=d.measure(root,root/"partial",jobs["report"])
            self.assertFalse(partial["eligible"])
            self.assertNotIn("screens",partial["summary"])
            d.write(root/"state/read-single02.json",dict(state="running"))
            with self.assertRaisesRegex(ValueError,"unfinished"):
                d.measure(root,root/"unready",jobs["report"])
            d.write(root/"state/read-single02.json",dict(state="done"))
            path=root/"receipts/read-single02.json"
            d.write(path,{**d.read(path),"fp":"other"})
            with self.assertRaisesRegex(ValueError,"source binding"):
                d.measure(root,root/"drift",jobs["report"])

    def test_batch_global_names(self):
        """Find late report-only references missed by import and syntax checks."""
        def functions(table):
            for child in table.get_children():
                yield child
                yield from functions(child)
        root=Path(__file__).resolve().parents[1]
        for folder in ("tools","robofidelity"):
            for path in (root/folder).glob("*02.py"):
                tree=symtable.symtable(path.read_text(encoding="utf8"),str(path),"exec")
                defined={s.get_name() for s in tree.get_symbols()
                         if s.is_assigned() or s.is_imported() or s.is_namespace()}
                known=defined|set(vars(builtins))|{"__file__","__name__","__doc__"}
                missing={(block.get_name(),s.get_name()) for block in functions(tree)
                         for s in block.get_symbols() if s.is_global() and s.is_referenced()
                         and s.get_name() not in known}
                self.assertEqual(missing,set(),str(path))

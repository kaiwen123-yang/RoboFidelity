"""Budget, selection, timing and forecast isolation tests. No remote or GPU calls."""
import unittest
from pathlib import Path
from robofidelity.behavior import ARMS,AXES,RULES,mode,substeps
from tools import rf_behavior_campaign as c
from tools.rf_world_state import digest,load

BASE=c.ROOT/"data/behavior"


def fake_screen(active=True):
    rows={}
    for j in (0,1):
        for a in ARMS:
            bad=a.endswith(("outcome","guard")) and not active
            v=dict(passed=130 if bad else 830,fall=920 if bad else 8)
            rows[c.label(j,a)]=dict(cohort=j,arm=a,pass_rate=v["passed"]/960,fall_rate=v["fall"]/1152,
                scores={"512":{"rows":{str(s):v for s in c.seeds(j)}}},training_s=2700.,eval_s=1100.)
    return rows


class Protocol(unittest.TestCase):
    def test_identity(self):
        p=load(BASE/"design.json")
        self.assertEqual(set(c.DISCOVERY),set(ARMS))
        self.assertEqual(len(p["waves"]),len(ARMS)*8)
        self.assertEqual(len(set(s for i in range(8) for s in c.seeds(i))),64)
        for f,h in p["programs"].items():self.assertEqual(digest(c.ROOT/f),h)
        self.assertEqual(p["preflight"],digest(BASE/"preflight.json"))
        for f in ("local","forecast"):self.assertEqual(p[f],digest(BASE/f"models/{f}.json"))
        self.assertEqual(p["prior"],digest(BASE/"historical.json"))
        self.assertEqual(p["replay"],digest(BASE/"checks/prior-eval.json"))
        self.assertTrue(load(BASE/"checks/prior-eval.json")["verified"])
        self.assertEqual(len(load(BASE/"preflight.json")["pilot"]),13)
        self.assertEqual(len(load(BASE/"models/historical-features.json")["rows"]),448)
        self.assertEqual(set(p["eval_points"]),set(range(64,513,64)))

    def test_quota(self):
        for a in AXES:
            values={substeps(a+"_"+m,512) for m in RULES}
            self.assertEqual(values,{838860800 if a=="N" else 524288000})
        self.assertEqual(substeps("coarse",512),419430400)
        self.assertEqual(substeps("high",512),838860800)
        self.assertEqual(mode("N_event"),"tolerance")
        self.assertEqual(mode("L_guard"),"split")
        for k in ("tolerance","split"):
            data=load(BASE/f"checks/{k}.json")
            self.assertEqual(data["comparisons"],49152)
            self.assertTrue(all(s["mismatch"]==0 for s in data["data"].values()))
            self.assertGreater(data["data"]["qpos"]["contrast"],0)

    def test_futility(self):
        eligible=c.screen(fake_screen())["keep"]
        self.assertEqual(len(eligible),11)
        self.assertEqual(c.screen(fake_screen(False))["keep"],[])
        cohort=fake_screen()
        for i in (0,1):
            cohort[c.label(i,"high")]["pass_rate"]=.10
        self.assertEqual(c.screen(cohort)["keep"],[])

    def test_deadline(self):
        plan=load(BASE/"design.json")
        self.assertEqual(c.next_block(2,plan,fake_screen(),c.LIMIT-600)[0],[])
        self.assertEqual(c.next_block(6,plan,fake_screen(),c.TARGET+1)[0],[])
        self.assertEqual(set(c.next_block(2,plan,fake_screen(),c.TARGET-120000)[0]),set(c.screen(fake_screen())["keep"]))
        self.assertEqual(c.ordered(0,ARMS),c.ordered(1,ARMS)[::-1])


if __name__=="__main__":unittest.main()

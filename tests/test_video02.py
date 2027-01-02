import unittest
from pathlib import Path
import tempfile
from tools.rf_batch26 import receipt

from tools import rf_video02 as movie


class VideoCases(unittest.TestCase):
    def test_released_cases(self):
        here=Path(__file__).resolve().parents[1]/"data/review02"
        z=movie.read(here/"replays.json")
        r=z["receipt"]
        self.assertEqual(r["duration_s"]*r["fps"],1500)
        self.assertEqual(r["sha256"],z["movie"]["sha256"])
        self.assertEqual(r["plan"],movie.read(here/"film02.json")["plan"])
        self.assertEqual(r["plan"],z["archive"]["plan"])
        self.assertEqual(z["results"]["source"],movie.sha(Path(movie.__file__)))
        same=0
        for (seed,a,b,_,_),row,diag in zip(movie.CASES,z["results"]["pairs"],z["motion"],strict=True):
            self.assertEqual(row["seed"],seed)
            self.assertEqual(diag["seed"],seed)
            self.assertEqual(row["chosen"],diag["panel"])
            for k,m,t in zip((a,b),row["records"],diag["sides"],strict=True):
                self.assertEqual(k,m["original"]["key"])
                self.assertEqual(m["native_pass"],m["original_case"]["pass"])
                self.assertEqual(m["duration"]/50,t["last_sec"])
                same+=m["native_cases_match"]
        self.assertEqual(same,298)

    def test_video_and_process_durations(self):
        with tempfile.TemporaryDirectory() as name:
            root=Path(name)
            f=root/"policy-pairs02.mp4"
            f.write_bytes(b"unit test")
            movie.write(root/"movie.json",dict(sha256=movie.sha(f),duration_s=60,frames=1500,fps=25))
            row=receipt("render","x",{},0,75,75,movie.movie_receipt(root))
            self.assertEqual((row["duration_s"],row["seconds"]),(60,75))

    def test_old_gpu_bits(self):
        bits="0102"+"00"*38
        x=dict(mask={k:bits for k in ("exchange_joint","before","dense_settled")},
               reason=[0]*384,first=[600]*384,exchange=[5]*320)
        self.assertTrue(movie.gpu(x,64)["pass"])
        self.assertTrue(movie.gpu(x,73)["pass"])
        self.assertFalse(movie.gpu(x,65)["pass"])
        with self.assertRaises(ValueError):
            movie.gpu(x,63)

    def test_fixed_selection(self):
        a={"pass":True,"fall":False,"before":True}
        b={"pass":False,"fall":True,"before":False}
        c={"pass":False,"fall":False,"before":False}
        rows=[(a,a),(c,a),(b,a),(b,c),(a,b),(b,a)]
        for focus,idx in (("gain",2),("survival",3),("hazard",4),("decline",4)):
            self.assertEqual(movie.pick(rows,focus),(idx,[1,1]))
        self.assertEqual(movie.pick([(a,a),(c,a)],"gain"),(1,[0,1]))
        self.assertEqual(movie.pick([(a,a),(a,a)],"gain"),(0,[0,0]))
        self.assertEqual(len({s for s,*_ in movie.CASES}),5)

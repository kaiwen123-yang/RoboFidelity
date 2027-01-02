import unittest

from tools import rf_video02 as movie


class VideoCases(unittest.TestCase):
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

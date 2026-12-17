"""Exact top-two policy with a constrained source inventory."""
from itertools import combinations
from pathlib import Path
import runpy, unittest

plan=runpy.run_path(str(Path(__file__).resolve().parents[1]/'tool/plan.py'))['plan']


class Planner(unittest.TestCase):
    def test_allowed_subset(self):
        keys=[(i,0,3) for i in range(7)]
        ledger={k:dict(samples=90-i,profiles=40-i,alone=i**2) for i,k in enumerate(keys)}
        paired={(keys[0],keys[1]):100,(keys[3],keys[4]):43}
        for size in range(8):
            for subset in combinations(keys,size):
                selection=plan(ledger,paired,subset)
                self.assertEqual(size,selection['eligible'])
                if size<2:
                    self.assertIsNone(selection['best_pair'])
                    continue
                optimum=max(ledger[a]['alone']+ledger[b]['alone']+paired.get((a,b),0)
                            for a,b in combinations(subset,2))
                self.assertEqual(optimum,selection['best_pair']['alone_plus_joint'])
                self.assertTrue(set(selection['best_pair']['keys'])<=set(subset))

    def test_no_candidates_and_bad_input(self):
        self.assertEqual(plan({},{},[])['one_gain'],0)
        for value in ('*',{},[[1,2.0,3]],[[0,-1,2]],[[0,1]],[[False,0,0]]):
            with self.assertRaises(ValueError):plan({},{},value)


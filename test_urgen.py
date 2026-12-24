"""Run with python -m unittest from the repository root."""
import unittest

from src.evaluation import evaluate
from src.generation import orders_for
from src.retrieval import zard
from src.uncertainty import aggregate


class PipelineTest(unittest.TestCase):
    def test_adaptive_depth(self):
        ids = "abcde"
        balanced = [ids[i:] + ids[:i] for i in range(5)]
        self.assertEqual(len(zard(balanced)["selected"]), 5)
        self.assertEqual(zard([ids]*5, scale=5)["selected"], ["a"])

    def test_multiple_selection(self):
        q = dict(question_type="multiple_select", options=dict(A="x", B="y", C="z"))
        result = aggregate(q, ["AB", "A", "AB", "B", "AB"], 0.5)
        self.assertEqual(result["pred"], "AB")
        scores = evaluate([dict(id="q", pred="AB", confidence=0.9)], {"q": "AC"})
        self.assertEqual(scores["exact"], 0)
        self.assertEqual(scores["acc"], 50)
        self.assertEqual(scores["oc"], 50)
        self.assertAlmostEqual(scores["ece"], 40)

    def test_order_and_tie(self):
        q = dict(question_type="single_select", options=dict(A="x", B="y", C="none of the above"))
        self.assertEqual(orders_for(q), [list("ABC")]*5)
        self.assertEqual(aggregate(q, list("BABAC"), 0.2)["pred"], "B")

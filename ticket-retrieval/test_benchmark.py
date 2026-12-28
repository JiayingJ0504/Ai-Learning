import unittest
import numpy as np
from benchmark import bm25, experiment, extract, generate, metrics, rank


class RetrievalTests(unittest.TestCase):
    def test_extraction(self):
        self.assertEqual(extract("so 12345 / SO-12345"), "12345")
        self.assertIsNone(extract("SO-12345 and SO-45678"))
        self.assertIsNone(extract("SO-123456"))

    def test_metrics_and_ties(self):
        self.assertEqual(rank(np.array([1., 2., 1.]), 2), 3)
        np.testing.assert_allclose(metrics([1, 2, 6]), [1/3, 2/3, 2/3, 5/9])

    def test_bm25(self):
        score = bm25(["late parcel", "broken parcel"])
        self.assertGreater(score("late")[0], score("late")[1])
        np.testing.assert_equal(score("unknown"), np.zeros(2))

    def test_paired_interventions(self):
        corpus = generate(42, 5)
        rows = list(experiment(42, 5))
        self.assertEqual(len(rows), 270)
        for a, b, c in zip(rows[::3], rows[1::3], rows[2::3]):
            self.assertEqual(a[2], c[2])
            self.assertEqual(corpus[a[2]][0], a[1])
            self.assertNotEqual(extract(c[4]), a[5])
            self.assertEqual(a[7:9], c[7:9])
            self.assertEqual(b[7:9], b[10:12])
            self.assertEqual(b[8], b[12])
            self.assertLessEqual(max(a[10:12]), 3)
            self.assertGreater(min(c[10:12]), 3)
            self.assertTrue(all(1 <= x <= 18 for x in a[7:]))

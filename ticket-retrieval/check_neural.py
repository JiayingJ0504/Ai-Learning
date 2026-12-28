"""Integration checks after running benchmark.py and neural.py."""
import csv
import unittest

import torch

from neural import CASES, NAMES, pool


class NeuralTests(unittest.TestCase):
    def test_pooling(self):
        hidden = torch.tensor([[[1.], [3.], [99.]]])
        mask = torch.tensor([[1, 1, 0]])
        self.assertEqual(pool(hidden, mask, "MiniLM").item(), 2.)
        self.assertEqual(pool(hidden, mask, "BGE").item(), 1.)

    def test_ranks(self):
        with open("ranks.csv") as f:
            old = {tuple(row[:4]): row[7:] for row in list(csv.reader(f))[1:]}
        with open("neural-ranks.csv") as f:
            reader = csv.DictReader(f)
            pairs = {}
            for row in reader:
                key = tuple(row[k] for k in ("seed", "customer", "target"))
                case = row["case"]
                ranks = [int(row[m]) for m in NAMES]
                self.assertTrue(all(1 <= r <= 18 for r in ranks))
                if case in CASES[:3]:
                    self.assertEqual(ranks[:6], list(map(int, old[key + (case,)])))
                if case in CASES[:4]:
                    self.assertEqual(ranks[6:8], pairs.setdefault(key, ranks[6:8]))
                if case == "valid":
                    self.assertLessEqual(max(ranks[8:10]), 3)
                elif case == "stale":
                    self.assertGreater(min(ranks[8:10]), 3)
                else:
                    self.assertEqual(ranks[6:8], ranks[8:10])
                    self.assertEqual(ranks[7], ranks[10])
            self.assertEqual(len(pairs), 3240)
            self.assertEqual(reader.line_num, 1 + len(CASES)*3240)

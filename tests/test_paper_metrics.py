"""Synthetic checks for Section 3.6. No data or trained weights are required."""
import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from scipy.stats import ttest_rel

from scripts.eval_paper_metrics import candidates, marginalize12, matches, operating_point, paired_csv, report


class TestPaperMetrics(unittest.TestCase):
    def test_paper_erasing(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        from train import PaperTrainer
        from yolo_gq.model import GQTrainer

        trainer = PaperTrainer.__new__(PaperTrainer)
        trainer.args = SimpleNamespace(erasing=1.0)
        torch.manual_seed(12)
        batch = {"img": torch.ones(2, 3, 64, 64)}
        with patch.object(GQTrainer, "preprocess_batch", return_value=batch):
            out = PaperTrainer.preprocess_batch(trainer, batch)
        self.assertTrue(all((image == 0).any() for image in out["img"]))

    def test_combo_order(self):
        states = marginalize12(torch.eye(12))
        for i, row in enumerate(states):
            self.assertEqual(row.nonzero().flatten().tolist(), [i // 6, 2 + i // 3 % 2, 4 + i % 3])

    def test_matching(self):
        boxes = torch.tensor([[0., 0., 10., 10.], [0., 0., 8., 10.]])
        scores = torch.zeros(2, 7)
        scores[:, 0] = torch.tensor([0.2, 0.8])
        scores[1, 2] = 0.35
        cls, loc = candidates(boxes, scores)
        self.assertEqual(len(cls["conf"]), 3)
        self.assertEqual(len(loc["conf"]), 2)
        self.assertAlmostEqual(loc["conf"][0].item(), 0.8)
        gt = dict(bboxes=boxes[:1], cls=torch.zeros(1))
        tp = matches(cls, gt)
        self.assertEqual(tp[:, 0].tolist(), [True, False, False])
        self.assertEqual(tp[:, -1].tolist(), [False, False, True])
        op = operating_point(tp, cls["conf"].numpy(), cls["cls"].numpy(), np.array([0]), 0)
        self.assertEqual(op["F1"], 1.0)

    def test_averages(self):
        ap = np.zeros((7, 10))
        ap[4:] = 1
        blank = (np.empty((0, 10), bool), np.empty(0), np.empty(0), np.arange(7))
        data = report(ap, np.ones(10), blank, blank)
        self.assertAlmostEqual(data["metrics"]["mAP@0.75"], 3 / 7)
        self.assertAlmostEqual(data["metrics"]["mAP_attr@0.5"], 1 / 3)
        self.assertEqual(data["metrics"]["Box AP@0.5:0.95"], 1)

    def test_pairs(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "example.csv"
            x = np.arange(5) / 10
            y = x ** 2
            with path.open("w", newline="") as fp:
                writer = csv.writer(fp)
                writer.writerow(["model", "seed", "split", "metric"])
                for i in range(5):
                    writer.writerow(["a", i, "test", x[i]])
                    writer.writerow(["b", 4-i, "test", y[4-i]])
            result = paired_csv(path, "a", "b", "metric")
            self.assertAlmostEqual(result["p_uncorrected"], ttest_rel(y, x).pvalue)
            self.assertAlmostEqual(result["gain_sd_pp"], 100 * np.std(y - x, ddof=1))
            with path.open("a") as fp:
                fp.write("a,0,test,0\n")
            with self.assertRaises(ValueError):
                paired_csv(path, "a", "b", "metric")

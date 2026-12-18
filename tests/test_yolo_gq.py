"""CPU checks for the released graph, attribute order and multi-label prediction."""

import unittest
from types import SimpleNamespace

import numpy as np
import torch
from yolo_gq import YOLOGQ
from yolo_gq.attributes import NAMES, check_names, summarize
from yolo_gq.hffe import HFFE
from yolo_gq.lcga import LCGA
from yolo_gq.model import GQPredictor
from yolo_gq.spectral import SQSFEB

from ultralytics.models.yolo.detect import DetectionValidator


class TestYOLOGQ(unittest.TestCase):
    def test_graph(self):
        wrapper = YOLOGQ()
        self.assertIs(wrapper.task_map["detect"]["validator"], DetectionValidator)
        model = wrapper.model.eval()
        self.assertEqual(len(model.model), 20)
        self.assertEqual(sum(p.numel() for p in model.parameters()), 3_444_266)
        self.assertEqual(model.stride.tolist(), [8, 16, 32])
        self.assertFalse(model.end2end)
        self.assertEqual(model.model[-1].reg_max, 16)
        for block, count in ((SQSFEB, 8), (LCGA, 1), (HFFE, 4)):
            self.assertEqual(sum(isinstance(layer, block) for layer in model.modules()), count)
        with torch.inference_mode():
            decoded, raw = model(torch.rand(1, 3, 640, 640))
        self.assertEqual(decoded.shape, (1, 11, 8400))
        self.assertEqual(raw["boxes"].shape, (1, 64, 8400))
        self.assertEqual(raw["scores"].shape, (1, 7, 8400))
        self.assertTrue(torch.isfinite(decoded).all())

    def test_class_order(self):
        check_names(dict(enumerate(NAMES)))
        with self.assertRaises(ValueError):
            check_names(list(reversed(NAMES)))

    def test_group_average_uses_class_ids(self):
        ids = [6, 5, 4, 3, 2, 1, 0]
        box = SimpleNamespace(
            ap_class_index=ids,
            ap50=[1, 1, 1, 0, 0, 0, 0],
            ap=[0.5, 0.5, 0.5, 0, 0, 0, 0],
            map50=3 / 7,
            map=1.5 / 7,
        )
        report = summarize(box)
        self.assertEqual(report["per_attribute"]["maturity"]["AP50"], 1.0)
        self.assertAlmostEqual(report["attribute_macro"]["AP50"], 1 / 3)
        self.assertAlmostEqual(report["attribute_macro"]["AP50-95"], 1 / 6)
        box.ap_class_index = ids[:-1]
        partial = summarize(box)
        self.assertEqual(partial["missing_class_ids"], [0])
        self.assertIsNone(partial["per_attribute"]["damage"])
        self.assertIsNone(partial["attribute_macro"])

    def test_multi_label_nms(self):
        predictor = GQPredictor(overrides={"conf": 0.25, "iou": 0.7, "device": "cpu"})
        predictor.model = SimpleNamespace(names=dict(enumerate(NAMES)))
        predictor.batch = (["sample.jpg"],)
        raw = torch.zeros(1, 11, 1)
        raw[0, :4, 0] = torch.tensor([32, 32, 16, 16])
        raw[0, [4, 6, 9], 0] = torch.tensor([0.9, 0.8, 0.7])
        image = np.zeros((64, 64, 3), dtype=np.uint8)
        results = predictor.postprocess(raw, torch.zeros(1, 3, 64, 64), [image])
        self.assertEqual(results[0].boxes.cls.tolist(), [0, 2, 5])


if __name__ == "__main__":
    unittest.main()

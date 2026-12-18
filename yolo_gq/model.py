"""YOLO-GQ integration with the Ultralytics 8.4.56 detection pipeline.

The graph builder and stride setup adapt the Ultralytics detection model.
SPDX-License-Identifier: AGPL-3.0-only
"""

from pathlib import Path

import torch
from torch import nn

from ultralytics import YOLO
from ultralytics.models.yolo.detect import DetectionPredictor, DetectionTrainer, DetectionValidator
from ultralytics.nn.modules import SPPF, C3k2, Conv
from ultralytics.nn.tasks import BaseModel, DetectionModel, temporary_modules, yaml_model_load
from ultralytics.utils import nms, ops
from ultralytics.utils.torch_utils import initialize_weights

from .attributes import NAMES, check_names
from .blocks import C2PSA_LCGA, C3k2_SQSFEB
from .head import MultiLabelDetectHead
from .hffe import HFFE

CONFIG = Path(__file__).resolve().parent / "configs" / "yolo-gq.yaml"
BLOCKS = {
    block.__name__: block for block in (Conv, C3k2_SQSFEB, SPPF, C2PSA_LCGA, HFFE, C3k2, MultiLabelDetectHead)
}

# Aliases only apply while reading a trusted checkpoint from the original research tree.
LEGACY = {
    "ultralytics.nn.extra_modules.c3k2_wrappers": "yolo_gq.blocks",
    "ultralytics.nn.extra_modules.transformer": "yolo_gq.blocks",
    "ultralytics.nn.extra_modules.SFEB": "yolo_gq.spectral",
    "ultralytics.nn.extra_modules.SQSFEB": "yolo_gq.spectral",
    "ultralytics.nn.extra_modules.LCGA": "yolo_gq.lcga",
    "ultralytics.nn.extra_modules.HFFE": "yolo_gq.hffe",
    "ultralytics.nn.modules.multilabel_head": "yolo_gq.head",
}


def build_graph(cfg, ch):
    """Build the single resolved graph without changing the installed parser."""
    layers, outputs, save = [], [], set()
    for i, (source, repeats, name, args) in enumerate(cfg["backbone"] + cfg["head"]):
        block = BLOCKS[name]
        indices = source if isinstance(source, list) else [source]
        inputs = [outputs[j] if outputs else ch for j in indices]
        save.update(j % i for j in indices if j != -1)
        channels, *params = args
        if block is MultiLabelDetectHead:
            layer = block(nc=channels, ch=tuple(inputs))
        elif block is HFFE:
            layer = block(inputs, channels)
        elif block in (C3k2, C3k2_SQSFEB, C2PSA_LCGA):
            layer = block(inputs[0], channels, repeats, *params)
        else:
            layer = block(inputs[0], channels, *params)
        layer.i, layer.f, layer.type = i, source, name
        layer.np = sum(p.numel() for p in layer.parameters())
        layers.append(layer)
        outputs.append(channels)
    return nn.Sequential(*layers), sorted(save)


class GQDetectionModel(DetectionModel):
    """Keep the upstream forward, loss, fusion and validation implementations."""

    def __init__(self, cfg=CONFIG, ch=3, nc=None, verbose=False):
        BaseModel.__init__(self)
        self.yaml = dict(cfg) if isinstance(cfg, dict) else yaml_model_load(cfg)
        if self.yaml["nc"] != 7 or nc not in (None, 7) or ch != 3:
            raise ValueError("YOLO-GQ requires RGB input and the seven grape attribute classes")
        self.yaml["channels"] = ch
        self.model, self.save = build_graph(self.yaml, ch)
        self.names = dict(enumerate(NAMES))
        self.inplace = True
        head = self.model[-1]
        head.inplace = self.inplace
        self.model.eval()
        head.training = True
        with torch.no_grad():
            features = self(torch.zeros(1, ch, 256, 256))["feats"]
        head.stride = self.stride = torch.tensor([256 / f.shape[-2] for f in features])
        self.model.train()
        head.bias_init()
        initialize_weights(self)
        if verbose:
            self.info()


class GQTrainer(DetectionTrainer):
    """Use the same graph when the trainer reconstructs its model."""

    def get_model(self, cfg=None, weights=None, verbose=True):
        check_names(self.data["names"])
        # A legacy .pt embeds the original unscaled YAML. Rebuild from the
        # resolved local graph before transferring its parameters.
        model = GQDetectionModel(CONFIG, ch=self.data["channels"], nc=self.data["nc"], verbose=verbose)
        if weights is not None:
            model.load(weights)
        return model


class GQPredictor(DetectionPredictor):
    """Keep multiple label candidates per box, as in DetectionValidator."""

    def postprocess(self, preds, img, orig_imgs, **kwargs):
        predictions = nms.non_max_suppression(
            preds,
            self.args.conf,
            self.args.iou,
            classes=self.args.classes,
            multi_label=True,
            agnostic=False,
            max_det=self.args.max_det,
            nc=7,
        )
        if not isinstance(orig_imgs, list):
            orig_imgs = ops.convert_torch2numpy_batch(orig_imgs)[..., ::-1]
        return self.construct_results(predictions, img, orig_imgs)


class YOLOGQ(YOLO):
    """Create YOLO-GQ from its YAML or a trusted, matching .pt checkpoint."""

    def __init__(self, weights=None, verbose=False):
        path = CONFIG if weights is None else Path(weights).expanduser().resolve(strict=True)
        if weights is None:
            super().__init__(str(path), task="detect", verbose=verbose)
        else:
            if path.suffix != ".pt":
                raise ValueError("Use a YOLO-GQ .pt checkpoint")
            with temporary_modules(modules=LEGACY):
                super().__init__(str(path), task="detect", verbose=verbose)
            check_names(self.model.names)
        if (
            len(self.model.model) != 20
            or not isinstance(self.model.model[-1], MultiLabelDetectHead)
            or sum(p.numel() for p in self.model.parameters()) != 3_444_266
        ):
            raise ValueError("Expected the 20-layer FFT YOLO-GQ model with 3,444,266 parameters")

    @property
    def task_map(self):
        return {
            "detect": {
                "model": GQDetectionModel,
                "trainer": GQTrainer,
                "validator": DetectionValidator,
                "predictor": GQPredictor,
            }
        }

import math

import torch
import torch.nn as nn

from ultralytics.nn.modules.conv import Conv, DWConv
from ultralytics.nn.modules.head import Detect


class MultiLabelDetectHead(Detect):
    """Three independent attribute towers and one shared box regressor.

    Historical module keys are retained for checkpoint compatibility. In order,
    cv3_maturity, cv3_damage and cv3_firmness predict the dataset groups
    damage (0-1), firmness (2-3), and maturity (4-6), respectively.
    """

    legacy = False

    def __init__(self, nc=7, ch=()):
        self.nc_maturity = 2
        self.nc_damage = 2
        self.nc_firmness = 3
        super().__init__(nc=nc, reg_max=16, end2end=False, ch=ch)
        c3 = max(ch[0], min(100, 16))
        self.cv3_maturity = nn.ModuleList(
            nn.Sequential(
                nn.Sequential(DWConv(x, x, 3), Conv(x, c3, 1)),
                nn.Sequential(DWConv(c3, c3, 3), Conv(c3, c3, 1)),
                nn.Conv2d(c3, self.nc_maturity, 1),
            )
            for x in ch
        )
        self.cv3_damage = nn.ModuleList(
            nn.Sequential(
                nn.Sequential(DWConv(x, x, 3), Conv(x, c3, 1)),
                nn.Sequential(DWConv(c3, c3, 3), Conv(c3, c3, 1)),
                nn.Conv2d(c3, self.nc_damage, 1),
            )
            for x in ch
        )
        self.cv3_firmness = nn.ModuleList(
            nn.Sequential(
                nn.Sequential(DWConv(x, x, 3), Conv(x, c3, 1)),
                nn.Sequential(DWConv(c3, c3, 3), Conv(c3, c3, 1)),
                nn.Conv2d(c3, self.nc_firmness, 1),
            )
            for x in ch
        )
        self._end2end = False

    def forward_head(self, x, box_head=None, cls_head=None):
        """Forward pass: concat bbox + 3 separate classification branches."""
        bs = x[0].shape[0]
        boxes = torch.cat([self.cv2[i](x[i]).view(bs, 4 * self.reg_max, -1) for i in range(self.nl)], dim=-1)
        mat = torch.cat(
            [self.cv3_maturity[i](x[i]).view(bs, self.nc_maturity, -1) for i in range(self.nl)], dim=-1
        )
        dam = torch.cat(
            [self.cv3_damage[i](x[i]).view(bs, self.nc_damage, -1) for i in range(self.nl)], dim=-1
        )
        fir = torch.cat(
            [self.cv3_firmness[i](x[i]).view(bs, self.nc_firmness, -1) for i in range(self.nl)], dim=-1
        )
        scores = torch.cat([mat, dam, fir], dim=1)
        return {"boxes": boxes, "scores": scores, "feats": x}

    @property
    def one2many(self):
        return {"box_head": None, "cls_head": None}

    @property
    def one2one(self):
        return {"box_head": None, "cls_head": None}

    def bias_init(self):
        """Initialize biases for all branches."""
        for i in range(self.nl):
            self.cv2[i][-1].bias.data[:] = 2.0
            self.cv3_maturity[i][-1].bias.data[:] = math.log(5 / 10000)
            self.cv3_damage[i][-1].bias.data[:] = math.log(5 / 10000)
            self.cv3_firmness[i][-1].bias.data[:] = math.log(5 / 10000)

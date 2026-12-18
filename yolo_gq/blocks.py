"""Backbone blocks for the fixed YOLO-GQ architecture."""

import torch.nn as nn

from ultralytics.nn.modules.block import C2PSA, C3k, C3k2, PSABlock

from .lcga import LCGA
from .spectral import SQSFEB


class C3k_SQSFEB(C3k):
    def __init__(self, c1, c2, n=1, shortcut=False, g=1, e=0.5, k=3):
        super().__init__(c1, c2, n, shortcut, g, e, k)
        c_ = int(c2 * e)
        self.m = nn.Sequential(*(SQSFEB(c_, c_) for _ in range(n)))


class C3k2_SQSFEB(C3k2):
    def __init__(self, c1, c2, n=1, c3k=False, e=0.5, g=1, shortcut=True):
        # Preserve the original positional binding in Ultralytics 8.4.56.
        # The temporary inner blocks are replaced below, but consume RNG state.
        super().__init__(c1, c2, n, c3k, e, attn=g, g=shortcut)
        self.m = nn.ModuleList(C3k_SQSFEB(self.c, self.c, 2, shortcut, g) for _ in range(n))


class PSABlock_LCGA(PSABlock):
    def __init__(self, c, attn_ratio=0.5, num_heads=4, shortcut=True) -> None:
        super().__init__(c, attn_ratio, num_heads, shortcut)

        self.attn = LCGA(c)


class C2PSA_LCGA(C2PSA):
    def __init__(self, c1, c2, n=1, e=0.5):
        super().__init__(c1, c2, n, e)

        self.m = nn.Sequential(
            *(PSABlock_LCGA(self.c, attn_ratio=0.5, num_heads=self.c // 64) for _ in range(n))
        )

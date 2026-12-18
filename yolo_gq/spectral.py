"""Local statistics, Fourier features and quality-guided fusion for YOLO-GQ."""

import torch
import torch.nn as nn
import torch.nn.functional as F


def _require_even_channels(channels, name):
    if channels <= 0:
        raise ValueError(f"{name} must be positive, got {channels}.")
    if channels % 2 != 0:
        raise ValueError(
            f"{name} must be even because the block splits channels into local/global halves, got {channels}."
        )


class ChannelAttention(nn.Module):
    def __init__(self, in_channels, reduction_ratio=16):
        super().__init__()
        hidden_channels = max(1, in_channels // reduction_ratio)
        self.conv = nn.Conv2d(in_channels, in_channels, kernel_size=3, stride=1, padding=1)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.fc = nn.Sequential(
            nn.Conv2d(in_channels, hidden_channels, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_channels, in_channels, kernel_size=1, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x):
        x = self.conv(x)
        avg_out = self.fc(self.avg_pool(x))
        max_out = self.fc(self.max_pool(x))
        return avg_out + max_out


class FourierUnit(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv_layer = nn.Conv2d(
            in_channels=in_channels * 2 + 2,
            out_channels=out_channels * 2,
            kernel_size=1,
            stride=1,
            padding=0,
            bias=False,
        )
        self.bn = nn.BatchNorm2d(out_channels * 2)
        self.relu = nn.ReLU(inplace=True)
        self.channel_attn = ChannelAttention(out_channels * 2)
        self.conv_layer2 = nn.Conv2d(
            in_channels=out_channels * 2,
            out_channels=out_channels * 2,
            kernel_size=1,
            stride=1,
            padding=0,
            bias=False,
        )

    def forward(self, x):
        batch, _, h, w = x.shape
        fft_dim = (-2, -1)

        # Pad spatial dims to nearest power of 2 for cuFFT half-precision compat
        import math

        def _next_pow2(n):
            if isinstance(n, int):
                return 1 << (n - 1).bit_length()
            return 2 ** int(math.ceil(math.log2(float(n))))

        hp2, wp2 = _next_pow2(h), _next_pow2(w)
        need_pad = (hp2 != h) or (wp2 != w)
        if need_pad:
            x = torch.nn.functional.pad(x, (0, wp2 - w, 0, hp2 - h), mode="reflect")

        with torch.amp.autocast(x.device.type, enabled=False):
            ffted = torch.fft.rfftn(x.float(), dim=fft_dim, norm="ortho")
        ffted = torch.stack((ffted.real, ffted.imag), dim=-1)
        ffted = ffted.permute(0, 1, 4, 2, 3).contiguous()
        ffted = ffted.view((batch, -1) + ffted.size()[3:])
        ffted = ffted.to(x.dtype)  # cast back to AMP dtype for conv layers

        height, width = ffted.shape[-2:]
        coords_vert = torch.linspace(0, 1, height, device=x.device, dtype=x.dtype)
        coords_hor = torch.linspace(0, 1, width, device=x.device, dtype=x.dtype)
        coords_vert = coords_vert[None, None, :, None].expand(batch, 1, height, width)
        coords_hor = coords_hor[None, None, None, :].expand(batch, 1, height, width)
        ffted = torch.cat((coords_vert, coords_hor, ffted), dim=1)

        ffted = self.conv_layer(ffted)
        ffted = self.relu(self.bn(ffted))
        ffted = ffted * self.channel_attn(ffted)
        ffted = self.conv_layer2(ffted)
        ffted = ffted.view((batch, -1, 2) + ffted.size()[2:])
        ffted = ffted.permute(0, 1, 3, 4, 2).contiguous()
        ffted = torch.complex(ffted[..., 0], ffted[..., 1])

        _save_dtype = x.dtype
        with torch.amp.autocast(x.device.type, enabled=False):
            output = torch.fft.irfftn(ffted, s=x.shape[-2:], dim=fft_dim, norm="ortho")
        output = output.to(_save_dtype)
        if need_pad:
            output = output[:, :, :h, :w]
        return output


class SpectralTransform(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=1, padding=1)
        self.fu = FourierUnit(out_channels, out_channels)
        self.conv2 = nn.Conv2d(
            in_channels + out_channels,
            out_channels,
            kernel_size=3,
            stride=1,
            padding=1,
        )

    def forward(self, x):
        x1 = self.conv1(x)
        x2 = self.fu(x1)
        return self.conv2(torch.cat([x, x2], dim=1))


class WindowStd(nn.Module):
    def __init__(self, kernel_size=3, channels=None, eps=1e-5):
        super().__init__()
        if isinstance(kernel_size, int):
            self.kernel_size = (kernel_size, kernel_size)
        else:
            if len(kernel_size) != 2:
                raise ValueError("kernel_size must be an int or a tuple of length 2.")
            self.kernel_size = kernel_size

        self.channels = channels
        self.eps = eps
        self.padding = (self.kernel_size[0] // 2, self.kernel_size[1] // 2)
        self.register_buffer("mean_kernel", torch.empty(0), persistent=False)

        if self.channels is not None:
            self._init_weight()

    def _init_weight(self, device=None, dtype=None):
        kernel_h, kernel_w = self.kernel_size
        kernel_area = kernel_h * kernel_w
        kernel = torch.ones(1, 1, kernel_h, kernel_w, device=device, dtype=dtype) / kernel_area
        self.mean_kernel = kernel.repeat(self.channels, 1, 1, 1)

    def forward(self, x):
        if x.ndim != 4:
            raise ValueError(f"Expected a 4D tensor (B, C, H, W), got shape {tuple(x.shape)}.")

        channels = x.shape[1]
        if self.channels is None:
            self.channels = channels
            self._init_weight(device=x.device, dtype=x.dtype)
        elif self.channels != channels:
            raise ValueError(
                f"Input channels ({channels}) do not match initialized channels ({self.channels})."
            )
        elif self.mean_kernel.device != x.device or self.mean_kernel.dtype != x.dtype:
            self._init_weight(device=x.device, dtype=x.dtype)

        x_padded = F.pad(
            x,
            pad=(self.padding[1], self.padding[1], self.padding[0], self.padding[0]),
            mode="reflect",
        )
        mean = F.conv2d(x_padded, self.mean_kernel, stride=1, padding=0, groups=channels)

        x_squared = x * x
        x_squared_padded = F.pad(
            x_squared,
            pad=(self.padding[1], self.padding[1], self.padding[0], self.padding[0]),
            mode="reflect",
        )
        mean_squared = F.conv2d(
            x_squared_padded,
            self.mean_kernel,
            stride=1,
            padding=0,
            groups=channels,
        )

        return torch.sqrt(torch.clamp(mean_squared - mean * mean, min=self.eps))


class FFC(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        _require_even_channels(in_channels, "in_channels")
        _require_even_channels(out_channels, "out_channels")

        self.local_in_channels = in_channels // 2
        self.global_in_channels = in_channels // 2
        self.local_out_channels = out_channels // 2
        self.global_out_channels = out_channels // 2

        self.convl2l = nn.Conv2d(
            self.local_in_channels,
            self.local_out_channels,
            kernel_size=3,
            stride=1,
            padding=1,
        )
        self.conv1 = nn.Conv2d(
            self.local_in_channels,
            self.local_out_channels,
            kernel_size=1,
            bias=False,
        )
        self.std = WindowStd(kernel_size=3, channels=self.local_in_channels)
        self.sigmoid = nn.Sigmoid()
        self.convg2g = SpectralTransform(self.global_in_channels, self.global_out_channels)

    def forward(self, x):
        if isinstance(x, tuple):
            x_l, x_g = x
        else:
            x_l, x_g = torch.split(
                x,
                [self.local_in_channels, self.global_in_channels],
                dim=1,
            )

        feature = self.convl2l(x_l)
        std = self.std(x_l)
        weight = self.sigmoid(self.conv1(std))
        out_xl = feature * weight
        out_xg = self.convg2g(x_g)
        return out_xl, out_xg


class FFC_BN_ACT(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        _require_even_channels(out_channels, "out_channels")
        self.ffc = FFC(in_channels, out_channels)
        self.bn_l = nn.BatchNorm2d(out_channels // 2)
        self.bn_g = nn.BatchNorm2d(out_channels // 2)
        self.act_l = nn.ReLU(inplace=True)
        self.act_g = nn.ReLU(inplace=True)

    def forward(self, x):
        x_l, x_g = self.ffc(x)
        x_l = self.act_l(self.bn_l(x_l))
        x_g = self.act_g(self.bn_g(x_g))
        return x_l, x_g


class SQSFEB(nn.Module):
    """Semantic Quality-guided Statistical Feature Enhancement Block (v2).

    Architecture (v2 optimizations):
        Input x (B, C, H, W)
            |
            Split -> x_l (C/2), x_g (C/2)
            |
            FFC_BN_ACT -> (x_l, x_g)
            FFC_BN_ACT -> (x_l, x_g)
            |
            Semantic Quality Branch (from FFC-enhanced features):
                semantic = Concat(x_l, x_g)
                Conv1x1 -> BN -> SiLU -> DWConv3x3 -> GAP -> Conv1x1 -> Sigmoid -> Q
            Split Q -> Q_l, Q_g
            x_l *= Q_l,  x_g *= Q_g
            |
            Cross Feature Interaction (parallel, BN-stabilised):
                local_old, global_old = x_l, x_g  # snapshot
                x_l = local_old + alpha * BN(Conv1x1(global_old))
                x_g = global_old + beta  * BN(Conv1x1(local_old))
            |
            Standard ResNet residual:
                Concat(x_l, x_g) -> Conv3x3 -> BN -> SiLU + Identity
            |
            Output (B, C_out, H, W)

    Args:
        in_channels: Input channels (must be even).
        out_channels: Output channels (must be even).
    """

    def __init__(self, in_channels, out_channels):
        super().__init__()
        _require_even_channels(in_channels, "in_channels")
        _require_even_channels(out_channels, "out_channels")
        self.in_channels = in_channels
        self.out_channels = out_channels

        # ---- Core FFC blocks ----
        self.conv1 = FFC_BN_ACT(in_channels, out_channels)
        self.conv2 = FFC_BN_ACT(out_channels, out_channels)

        # ---- Semantic Quality Branch ----
        sq_mid = max(out_channels // 4, 8)
        self.sq_conv1 = nn.Conv2d(out_channels, sq_mid, kernel_size=1, bias=False)
        self.sq_bn1 = nn.BatchNorm2d(sq_mid)
        self.sq_act1 = nn.SiLU(inplace=True)
        self.sq_dw = nn.Conv2d(sq_mid, sq_mid, kernel_size=3, padding=1, groups=sq_mid, bias=False)
        self.sq_bn2 = nn.BatchNorm2d(sq_mid)
        self.sq_act2 = nn.SiLU(inplace=True)
        self.sq_gap = nn.AdaptiveAvgPool2d(1)
        self.sq_conv2 = nn.Conv2d(sq_mid, out_channels, kernel_size=1, bias=False)
        self.sq_sigmoid = nn.Sigmoid()

        # ---- Cross Feature Interaction ----
        half_out = out_channels // 2
        self.cross_conv_g2l = nn.Conv2d(half_out, half_out, kernel_size=1, bias=False)
        self.cross_bn_g2l = nn.BatchNorm2d(half_out)
        self.cross_conv_l2g = nn.Conv2d(half_out, half_out, kernel_size=1, bias=False)
        self.cross_bn_l2g = nn.BatchNorm2d(half_out)
        self.alpha = nn.Parameter(torch.zeros(1))
        self.beta = nn.Parameter(torch.zeros(1))

        # ---- Shortcut ----
        if in_channels == out_channels:
            self.shortcut = nn.Identity()
        else:
            self.shortcut = nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=1, padding=0)

        # ---- Final fusion ----
        self.fuse_conv = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1)
        self.fuse_bn = nn.BatchNorm2d(out_channels)
        self.fuse_act = nn.SiLU(inplace=True)

    def forward(self, x):
        """Forward pass.

        Args:
            x: Tensor of shape (B, in_channels, H, W).

        Returns:
            Tensor of shape (B, out_channels, H, W).
        """
        if x.ndim != 4:
            raise ValueError("Expected a 4D tensor (B, C, H, W)")
        if x.shape[1] != self.in_channels:
            raise ValueError("Channel mismatch")

        identity = self.shortcut(x)

        # ---- Split and FFC processing ----
        x_l, x_g = torch.split(x, [self.in_channels // 2, self.in_channels // 2], dim=1)
        x_l, x_g = self.conv1((x_l, x_g))
        x_l, x_g = self.conv2((x_l, x_g))

        # ---- Semantic Quality Branch ----
        semantic = torch.cat([x_l, x_g], dim=1)  # (B, out_c, H, W)
        q = self.sq_act1(self.sq_bn1(self.sq_conv1(semantic)))  # (B, sq_mid, H, W)
        q = self.sq_act2(self.sq_bn2(self.sq_dw(q)))  # (B, sq_mid, H, W)
        q = self.sq_gap(q)  # (B, sq_mid, 1, 1)
        q = self.sq_sigmoid(self.sq_conv2(q))  # (B, out_c, 1, 1)

        half_out = self.out_channels // 2
        q_l, q_g = torch.split(q, [half_out, half_out], dim=1)
        x_l = x_l * q_l
        x_g = x_g * q_g

        # ---- Cross Feature Interaction ----
        local_old, global_old = x_l, x_g
        x_l = local_old + self.alpha * self.cross_bn_g2l(self.cross_conv_g2l(global_old))
        x_g = global_old + self.beta * self.cross_bn_l2g(self.cross_conv_l2g(local_old))

        # ---- Standard ResNet residual ----
        fused = torch.cat([x_l, x_g], dim=1)
        out = self.fuse_conv(fused)
        out = self.fuse_act(self.fuse_bn(out))
        out = out + identity
        return out

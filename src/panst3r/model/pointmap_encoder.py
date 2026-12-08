import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class PointMapEncoder(nn.Module):
    """Map a per-pixel pointmap to per-patch feature tokens.

    Pipeline:
        (B, N, H, W, 3)
            -> permute to (B, N, 3, H, W)
            -> per-channel z-normalization over (B, N, H, W)
            -> sinusoidal encoding -> (B*N, 6*num_freqs, H, W)
            -> 3 conv layers downsample (H, W) -> (H/4, W/4) and project to out_dim
            -> bilinear interpolate to (H/patch_size, W/patch_size)
            -> reshape to (B, N, num_patches, out_dim)
    """

    def __init__(self, out_dim: int = 2048, num_freqs: int = 10, patch_size: int = 14):
        super().__init__()
        self.out_dim = out_dim
        self.num_freqs = num_freqs
        self.patch_size = patch_size

        freqs = (2.0 ** torch.arange(num_freqs)) * math.pi
        self.register_buffer("freqs", freqs.view(1, num_freqs, 1, 1, 1), persistent=False)

        enc_ch = 3 * 2 * num_freqs
        mid1, mid2 = 256, 1024

        def _block(cin, cout, stride, groups):
            return nn.Sequential(
                nn.Conv2d(cin, cout, kernel_size=3, stride=stride, padding=1),
                nn.GroupNorm(groups, cout),
                nn.GELU(),
            )

        self.conv = nn.Sequential(
            _block(enc_ch, mid1, stride=2, groups=32),
            _block(mid1, mid2, stride=2, groups=32),
            _block(mid2, out_dim, stride=1, groups=32),
        )

    def _z_normalize(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, N, 3, H, W); compute per-channel mean/std over (B, N, H, W)
        mean = x.mean(dim=(0, 1, 3, 4), keepdim=True)
        std = x.std(dim=(0, 1, 3, 4), keepdim=True)
        return (x - mean) / (std + 1e-6)

    def _sinusoidal_encode(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, N, 3, H, W) -> (B*N, 6*num_freqs, H, W)
        B, N, C, H, W = x.shape
        x = x.view(B * N, 1, C, H, W)
        scaled = x * self.freqs  # (B*N, num_freqs, 3, H, W)
        sin = torch.sin(scaled)
        cos = torch.cos(scaled)
        enc = torch.cat([sin, cos], dim=2)  # (B*N, num_freqs, 6, H, W)
        return enc.reshape(B * N, self.num_freqs * 2 * C, H, W)

    def forward(self, points: torch.Tensor) -> torch.Tensor:
        # points: (B, N, H, W, 3)
        assert points.dim() == 5 and points.shape[-1] == 3, (
            f"Expected (B, N, H, W, 3), got {tuple(points.shape)}"
        )
        B, N, H, W, _ = points.shape

        x = points.permute(0, 1, 4, 2, 3).contiguous()  # (B, N, 3, H, W)
        x = self._z_normalize(x)
        x = self._sinusoidal_encode(x)  # (B*N, enc_ch, H, W)
        x = self.conv(x)  # (B*N, out_dim, H/4, W/4)

        ph, pw = H // self.patch_size, W // self.patch_size
        x = F.interpolate(x, size=(ph, pw), mode="bilinear", align_corners=False)

        x = x.flatten(2).transpose(1, 2).contiguous()  # (B*N, ph*pw, out_dim)
        return x.view(B, N, ph * pw, self.out_dim)


class PointMapEmbedder(nn.Module):
    """Encode pointmaps with fixed random Fourier features (no learnable parameters).

    Adapted from SAM's PositionEmbeddingRandom (which encodes 2D coords) to 3D
    pointmap input. The Gaussian projection matrix is a non-trainable buffer,
    so the entire module is frozen by construction — useful as a deterministic
    pointmap-to-token map that can be plugged in alongside PointMapEncoder.

    Pipeline:
        (B, N, H, W, 3)
            -> per-channel z-normalization over (B, N, H, W)     [optional]
            -> Gaussian projection (3 -> out_dim/2) + sin/cos    -> (B, N, H, W, out_dim)
            -> avg-pool patch_size x patch_size blocks           -> (B, N, ph, pw, out_dim)
            -> flatten patches                                   -> (B, N, ph*pw, out_dim)
    """

    def __init__(self, out_dim: int = 2048, scale: float = 1.0,
                 normalize: bool = True, patch_size: int = 14):
        super().__init__()
        if out_dim % 2 != 0:
            raise ValueError(f"out_dim must be even (sin+cos halves), got {out_dim}")
        self.out_dim = out_dim
        self.patch_size = patch_size
        self.normalize = normalize
        num_pos_feats = out_dim // 2
        if scale <= 0.0:
            scale = 1.0
        # Fixed random projection: not learned, persisted as a buffer so it
        # round-trips with checkpoints.
        self.register_buffer(
            "positional_encoding_gaussian_matrix",
            scale * torch.randn((3, num_pos_feats)),
        )

    def _pe_encoding(self, coords: torch.Tensor) -> torch.Tensor:
        # coords: (..., 3) -> (..., out_dim)
        proj = coords @ self.positional_encoding_gaussian_matrix
        proj = 2.0 * math.pi * proj
        return torch.cat([torch.sin(proj), torch.cos(proj)], dim=-1)

    @staticmethod
    def _z_normalize(points: torch.Tensor) -> torch.Tensor:
        # points: (B, N, H, W, 3) — per-channel z-norm over the (B, N, H, W) axes
        mean = points.mean(dim=(0, 1, 2, 3), keepdim=True)
        std = points.std(dim=(0, 1, 2, 3), keepdim=True)
        return (points - mean) / (std + 1e-6)

    def forward(self, points: torch.Tensor) -> torch.Tensor:
        assert points.dim() == 5 and points.shape[-1] == 3, (
            f"Expected (B, N, H, W, 3), got {tuple(points.shape)}"
        )
        B, N, H, W, _ = points.shape
        ps = self.patch_size
        assert H % ps == 0 and W % ps == 0, (
            f"H,W must be divisible by patch_size={ps}; got H={H} W={W}"
        )
        x = self._z_normalize(points) if self.normalize else points
        x = self._pe_encoding(x)  # (B, N, H, W, out_dim)

        ph, pw = H // ps, W // ps
        x = x.view(B, N, ph, ps, pw, ps, self.out_dim).mean(dim=(3, 5))
        return x.reshape(B, N, ph * pw, self.out_dim)

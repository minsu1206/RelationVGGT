# Copyright (C) 2025-present Naver Corporation. All rights reserved.
"""Upscaler using a gradual 2x upscaling with a series of MLP + pixel shuffle layers"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from croco.models.blocks import Mlp

class PixelShuffleUpscaler(nn.Module):
    """Upscaler using a gradual 2x upscaling with a series of MLP + pixel shuffle layers"""

    def __init__(self, input_dim, patch_size=16, hidden_dim_factor=4, fp_dim=[768,512,384,256], fp_activation=nn.GELU, **kwargs):
        super().__init__()
        self.fp_dim = fp_dim
        self.patch_size = patch_size

        self.proj_8 = Mlp(in_features=input_dim, hidden_features=int(hidden_dim_factor*input_dim),
                          act_layer=fp_activation, out_features=fp_dim[1]*4)

        self.proj_4 = Mlp(in_features=fp_dim[1], hidden_features=int(hidden_dim_factor*fp_dim[1]),
                          act_layer=fp_activation, out_features=fp_dim[2]*4)

        self.proj_2 = Mlp(in_features=fp_dim[2], hidden_features=int(hidden_dim_factor*fp_dim[2]),
                          act_layer=fp_activation, out_features=fp_dim[3]*4)

        self.proj_16 = Mlp(in_features=input_dim, hidden_features=int(hidden_dim_factor*input_dim),
                           act_layer=fp_activation, out_features=fp_dim[0])

        self.fpn_strides = [16, 8, 4, 2]


    def forward(self, feats, img_shape):
        feats = feats[0] # Needed for transpose magic
        H, W = img_shape
        hs, ws = H // self.patch_size, W // self.patch_size # Size of patch features

        B = feats.shape[0]

        # FPN features
        f8 = self.proj_8(feats)
        f8 = f8.transpose(-1,-2).view(B, -1, hs, ws)
        f8 = F.pixel_shuffle(f8, 2)

        f4 = self.proj_4(f8.flatten(-2).transpose(-1,-2))
        f4 = f4.transpose(-1,-2).view(B, -1, hs*2, ws*2)
        f4 = F.pixel_shuffle(f4, 2)

        f2 = self.proj_2(f4.flatten(-2).transpose(-1,-2))
        f2 = f2.transpose(-1,-2).view(B, -1, hs*4, ws*4)
        f2 = F.pixel_shuffle(f2, 2)

        # Patch features
        f16 = self.proj_16(feats)
        f16 = f16.transpose(-1,-2).view(B, -1, hs, ws)

        fpn = [f16] # Used in cross-attention
        mask_feats = f2 # Used in mask prediction (dot product)

        return fpn, mask_feats

class PixelShuffleUpscalerCustom(nn.Module):
    """Upscaler using a gradual 2x upscaling with a series of MLP + pixel shuffle layers.
    upsample_degree: number of pixel-shuffle stages (0=none, 1=proj_8, 2=proj_8+proj_4, 3=proj_8+proj_4+proj_2).
    """
    # NOTE: Patch size is 14 for VGGT & Pi3
    def __init__(self, input_dim, patch_size=14,
                 hidden_dim_factor=4,
                 fp_dim=[768, 512, 384, 256],
                 fp_activation=nn.GELU,
                 last_dim=1024,  # for open-vocab
                 upsample_degree=3,
                 **kwargs):
        super().__init__()
        self.fp_dim = fp_dim
        self.patch_size = patch_size
        self.upsample_degree = upsample_degree

        if upsample_degree >= 1:
            self.proj_8 = Mlp(
                in_features=input_dim,
                hidden_features=int(hidden_dim_factor * input_dim),
                act_layer=fp_activation,
                out_features=fp_dim[1] * 4,
            )
        if upsample_degree >= 2:
            self.proj_4 = Mlp(
                in_features=fp_dim[1],
                hidden_features=int(hidden_dim_factor * fp_dim[1]),
                act_layer=fp_activation,
                out_features=fp_dim[2] * 4,
            )
        if upsample_degree >= 3:
            self.proj_2 = Mlp(
                in_features=fp_dim[2],
                hidden_features=int(hidden_dim_factor * fp_dim[2]),
                act_layer=fp_activation,
                out_features=fp_dim[3] * 4,
            )

        # conv1x1 input dim: last stage output (degree 0 -> input_dim, 1 -> fp_dim[1], 2 -> fp_dim[2], 3 -> fp_dim[3])
        conv_in = input_dim if upsample_degree == 0 else fp_dim[upsample_degree]
        self.conv1x1 = nn.Conv2d(conv_in, last_dim, kernel_size=1)

    def forward(self, feats, img_shape, no_upsample=False):
        feats = feats[0]  # Needed for transpose magic
        H, W = img_shape
        hs, ws = H // self.patch_size, W // self.patch_size
        B = feats.shape[0]
        d = self.upsample_degree

        if d == 0:
            # No pixel shuffle: (B, L, C) -> (B, C, hs, ws) -> conv1x1
            x = feats.transpose(-1, -2).view(B, -1, hs, ws)
            mask_feats = self.conv1x1(x)
            return None, mask_feats
        
        if no_upsample:
            x = feats.transpose(-1, -2).view(B, -1, hs, ws)
            return None, x

        # Degree >= 1: proj_8 + pixel_shuffle -> (B, fp_dim[1], hs*2, ws*2)
        x = self.proj_8(feats)
        x = x.transpose(-1, -2).view(B, -1, hs, ws)
        x = F.pixel_shuffle(x, 2)
        if d == 1:
            mask_feats = self.conv1x1(x)
            return None, mask_feats

        # Degree >= 2: proj_4 + pixel_shuffle -> (B, fp_dim[2], hs*4, ws*4)
        x = self.proj_4(x.flatten(-2).transpose(-1, -2))
        x = x.transpose(-1, -2).view(B, -1, hs * 2, ws * 2)
        x = F.pixel_shuffle(x, 2)
        if d == 2:
            mask_feats = self.conv1x1(x)
            return None, mask_feats

        # Degree >= 3: proj_2 + pixel_shuffle -> (B, fp_dim[3], hs*8, ws*8)
        x = self.proj_2(x.flatten(-2).transpose(-1, -2))
        x = x.transpose(-1, -2).view(B, -1, hs * 4, ws * 4)
        x = F.pixel_shuffle(x, 2)
        mask_feats = self.conv1x1(x)
        return None, mask_feats
    
# PyTorch bilinear interpolate (CUDA NHWC path) fails when output numel >= INT_MAX
_INT_MAX = 2**31 - 1


def _safe_interpolate(x: torch.Tensor, size, mode: str = "bilinear", align_corners: bool = False) -> torch.Tensor:
    """Interpolate in batch chunks when output would exceed INT_MAX elements."""
    B, C, _, _ = x.shape
    H, W = size
    out_numel = B * C * H * W
    if out_numel < _INT_MAX:
        return F.interpolate(x, size=size, mode=mode, align_corners=align_corners)
    # Chunk batch so each chunk's output has < INT_MAX elements
    max_b = max(1, _INT_MAX // (C * H * W))
    out_list = []
    for i in range(0, B, max_b):
        chunk = x[i : i + max_b]
        out_list.append(F.interpolate(chunk, size=size, mode=mode, align_corners=align_corners))
    return torch.cat(out_list, dim=0)

class SimpleUpscaler(nn.Module):
    """Simple upscaler using a 1x1 convolution"""
    # Refert to mvggt/models/mvggt_training.py / self.mask_decoder
    def __init__(self, input_dim, hidden_dim=384, last_dim=1024, **kwargs):
        super().__init__()
        self.tag = "SimpleUpscaler"
        self.mask_decoder = nn.Sequential(
                nn.Conv2d(input_dim, hidden_dim, 3, padding=1),
                nn.ReLU(),
                nn.Conv2d(hidden_dim, hidden_dim, 3, padding=1),
                nn.ReLU(),
                nn.Conv2d(hidden_dim, last_dim, 1)
            )

    def forward(self, feats, img_shape, no_upsample=False):
        feats = feats[0]  # Needed for transpose magic
        H, W = img_shape
        hs, ws = H // 14, W // 14  # 14 is patch size for VGGT
        B = feats.shape[0]
        feats = feats.transpose(-1, -2).reshape(B, -1, hs, ws)
        mask = self.mask_decoder(feats)
        if no_upsample:
            return None, mask
        mask = _safe_interpolate(mask, size=(H, W), mode="bilinear", align_corners=False)
        return None, mask
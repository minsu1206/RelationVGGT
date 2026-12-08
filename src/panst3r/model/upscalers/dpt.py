# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.


# Inspired by https://github.com/DepthAnything/Depth-Anything-V2


##### From https://github.com/facebookresearch/vggt/blob/main/vggt/heads/dpt_head.py #####

import os
from typing import List, Dict, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
# head_act and utils are optional; loaded lazily inside the methods that use them.


class DPTHead(nn.Module):
    """
    DPT  Head for dense prediction tasks.

    This implementation follows the architecture described in "Vision Transformers for Dense Prediction"
    (https://arxiv.org/abs/2103.13413). The DPT head processes features from a vision transformer
    backbone and produces dense predictions by fusing multi-scale features.

    Args:
        dim_in (int): Input dimension (channels).
        patch_size (int, optional): Patch size. Default is 14.
        output_dim (int, optional): Number of output channels. Default is 4.
        activation (str, optional): Activation type. Default is "inv_log".
        conf_activation (str, optional): Confidence activation type. Default is "expp1".
        features (int, optional): Feature channels for intermediate representations. Default is 256.
        out_channels (List[int], optional): Output channels for each intermediate layer.
        intermediate_layer_idx (List[int], optional): Indices of layers from aggregated tokens used for DPT.
        pos_embed (bool, optional): Whether to use positional embedding. Default is True.
        feature_only (bool, optional): If True, return features only without the last several layers and activation head. Default is False.
        down_ratio (int, optional): Downscaling factor for the output resolution. Default is 1.
    """

    def __init__(
        self,
        dim_in: int,
        patch_size: int = 14,
        output_dim: int = 4,
        activation: str = "inv_log",
        conf_activation: str = "expp1",
        features: int = 256,
        out_channels: List[int] = [256, 512, 1024, 1024],
        intermediate_layer_idx: List[int] = [4, 7, 10, -1],
        pos_embed: bool = False,
        feature_only: bool = True,
        down_ratio: int = 1,
    ) -> None:
        super(DPTHead, self).__init__()
        self.tag = "DPTHead"
        self.patch_size = patch_size
        self.activation = activation
        self.conf_activation = conf_activation
        self.pos_embed = pos_embed
        self.feature_only = feature_only
        self.down_ratio = down_ratio
        self.intermediate_layer_idx = intermediate_layer_idx

        n = len(intermediate_layer_idx)
        self.n_layers = n
        assert len(out_channels) >= n, (
            f"out_channels must have at least {n} elements, got {len(out_channels)}"
        )
        out_channels = list(out_channels[:n])

        self.norm = nn.LayerNorm(dim_in)

        # Projection layers for each output channel from tokens.
        self.projects = nn.ModuleList(
            [nn.Conv2d(in_channels=dim_in, out_channels=oc, kernel_size=1, stride=1, padding=0) for oc in out_channels]
        )

        # Resize layers for upsampling feature maps — build the full 4-entry
        # pattern and slice to the first n entries so the module list is adaptive.
        _all_resize = [
            nn.ConvTranspose2d(
                in_channels=out_channels[0], out_channels=out_channels[0], kernel_size=4, stride=4, padding=0
            ),
            nn.ConvTranspose2d(
                in_channels=out_channels[1] if n > 1 else out_channels[0],
                out_channels=out_channels[1] if n > 1 else out_channels[0],
                kernel_size=2, stride=2, padding=0,
            ),
            nn.Identity(),
            nn.Identity(),
        ]
        self.resize_layers = nn.ModuleList(_all_resize[:n])

        self.scratch = _make_scratch(out_channels, features, expand=False)

        # Attach additional modules to scratch.
        self.scratch.stem_transpose = None
        # Create refinenet1 … refinenet{n} dynamically.
        # The coarsest block (refinenet{n}) has no residual connection;
        # all finer blocks do.
        for i in range(1, n + 1):
            setattr(
                self.scratch,
                f'refinenet{i}',
                _make_fusion_block(features, has_residual=(i != n)),
            )

        head_features_1 = features
        head_features_2 = 32

        if feature_only:
            # original
            # self.scratch.output_conv1 = nn.Conv2d(head_features_1, head_features_1, kernel_size=3, stride=1, padding=1)
            # custom
            self.scratch.output_conv1 = nn.Conv2d(head_features_1, output_dim, kernel_size=1)
        else:
            self.scratch.output_conv1 = nn.Conv2d(
                head_features_1, head_features_1 // 2, kernel_size=3, stride=1, padding=1
            )
            conv2_in_channels = head_features_1 // 2

            self.scratch.output_conv2 = nn.Sequential(
                nn.Conv2d(conv2_in_channels, head_features_2, kernel_size=3, stride=1, padding=1),
                nn.ReLU(inplace=True),
                nn.Conv2d(head_features_2, output_dim, kernel_size=1, stride=1, padding=0),
            )

    def forward(
        self,
        aggregated_tokens_list: List[torch.Tensor],
        images: torch.Tensor,
        patch_start_idx: int,
        frames_chunk_size: int = 8,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """
        Forward pass through the DPT head, supports processing by chunking frames.
        Args:
            aggregated_tokens_list (List[Tensor]): List of token tensors from different transformer layers.
            images (Tensor): Input images with shape [B, S, 3, H, W], in range [0, 1].
            patch_start_idx (int): Starting index for patch tokens in the token sequence.
                Used to separate patch tokens from other tokens (e.g., camera or register tokens).
            frames_chunk_size (int, optional): Number of frames to process in each chunk.
                If None or larger than S, all frames are processed at once. Default: 8.

        Returns:
            Tensor or Tuple[Tensor, Tensor]:
                - If feature_only=True: Feature maps with shape [B, S, C, H, W]
                - Otherwise: Tuple of (predictions, confidence) both with shape [B, S, 1, H, W]
        
        feature
        | `projects` | `(D + 1) * S` | (384+1) * 1056 = **406.6K** |
        | `resize_layers` | `oc[0]² * 16 + oc[0] + oc[1]² * 4 + oc[1]` | 96²*16+96+192²*4+192 = **295.2K** |
        | `norm` | `2 * D` | 2*384 = **0.8K** |
        | `scratch.layer{i}_rn` | `9 * f * S` (no bias) | 9*384*1056 = **3657.2K** |
        | `scratch.output_conv1` | `f * output_dim + output_dim` | 384*1024+1024 = **394.2K** |
        | `scratch.refinenet1..n-1` (has_residual=True) | `(n-1) * (37f² + 5f)` | 3*(37*384²+5*384) = **16,380K** | * dominant
        | `scratch.refinenet{n}` (has_residual=False) | `19f² + 3f` | 19*384²+3*384 = **2803K** | * dominant
        """
        B, S, _, H, W = images.shape

        # If frames_chunk_size is not specified or greater than S, process all frames at once
        if frames_chunk_size is None or frames_chunk_size >= S:
            return self._forward_impl(aggregated_tokens_list, images, patch_start_idx)

        # Otherwise, process frames in chunks to manage memory usage
        assert frames_chunk_size > 0

        # Process frames in batches
        all_preds = []
        all_conf = []

        for frames_start_idx in range(0, S, frames_chunk_size):
            frames_end_idx = min(frames_start_idx + frames_chunk_size, S)

            # Process batch of frames
            if self.feature_only:
                chunk_output = self._forward_impl(
                    aggregated_tokens_list, images, patch_start_idx, frames_start_idx, frames_end_idx
                )
                all_preds.append(chunk_output)
            else:
                chunk_preds, chunk_conf = self._forward_impl(
                    aggregated_tokens_list, images, patch_start_idx, frames_start_idx, frames_end_idx
                )
                all_preds.append(chunk_preds)
                all_conf.append(chunk_conf)

        # Concatenate results along the sequence dimension
        if self.feature_only:
            return torch.cat(all_preds, dim=1)
        else:
            return torch.cat(all_preds, dim=1), torch.cat(all_conf, dim=1)

    def _forward_impl(
        self,
        aggregated_tokens_list: List[torch.Tensor],
        images: torch.Tensor,
        patch_start_idx: int,
        frames_start_idx: int = None,
        frames_end_idx: int = None,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """
        Implementation of the forward pass through the DPT head.

        This method processes a specific chunk of frames from the sequence.

        Args:
            aggregated_tokens_list (List[Tensor]): List of token tensors from different transformer layers.
            images (Tensor): Input images with shape [B, S, 3, H, W].
            patch_start_idx (int): Starting index for patch tokens.
            frames_start_idx (int, optional): Starting index for frames to process.
            frames_end_idx (int, optional): Ending index for frames to process.

        Returns:
            Tensor or Tuple[Tensor, Tensor]: Feature maps or (predictions, confidence).
        """
        if frames_start_idx is not None and frames_end_idx is not None:
            images = images[:, frames_start_idx:frames_end_idx].contiguous()

        B, S, _, H, W = images.shape

        patch_h, patch_w = H // self.patch_size, W // self.patch_size

        out = []
        dpt_idx = 0

        for layer_idx in self.intermediate_layer_idx:
            x = aggregated_tokens_list[layer_idx][:, :, patch_start_idx:]

            # Select frames if processing a chunk
            if frames_start_idx is not None and frames_end_idx is not None:
                x = x[:, frames_start_idx:frames_end_idx]

            x = x.reshape(B * S, -1, x.shape[-1])

            x = self.norm(x)

            x = x.permute(0, 2, 1).reshape((x.shape[0], x.shape[-1], patch_h, patch_w))

            x = self.projects[dpt_idx](x)
            if self.pos_embed:
                x = self._apply_pos_embed(x, W, H)
            x = self.resize_layers[dpt_idx](x)

            out.append(x)
            dpt_idx += 1

        # Fuse features from multiple layers.
        out = self.scratch_forward(out)
        # Interpolate fused output to match target image resolution.
        out = custom_interpolate(
            out,
            (int(patch_h * self.patch_size / self.down_ratio), int(patch_w * self.patch_size / self.down_ratio)),
            mode="bilinear",
            align_corners=True,
        )

        if self.pos_embed:
            out = self._apply_pos_embed(out, W, H)

        if self.feature_only:
            return out.view(B, S, *out.shape[1:])

        from .head_act import activate_head
        out = self.scratch.output_conv2(out)
        preds, conf = activate_head(out, activation=self.activation, conf_activation=self.conf_activation)

        preds = preds.view(B, S, *preds.shape[1:])
        conf = conf.view(B, S, *conf.shape[1:])
        return preds, conf

    def _apply_pos_embed(self, x: torch.Tensor, W: int, H: int, ratio: float = 0.1) -> torch.Tensor:
        """
        Apply positional embedding to tensor x.
        """
        from .utils import create_uv_grid, position_grid_to_embed
        patch_w = x.shape[-1]
        patch_h = x.shape[-2]
        pos_embed = create_uv_grid(patch_w, patch_h, aspect_ratio=W / H, dtype=x.dtype, device=x.device)
        pos_embed = position_grid_to_embed(pos_embed, x.shape[1])
        pos_embed = pos_embed * ratio
        pos_embed = pos_embed.permute(2, 0, 1)[None].expand(x.shape[0], -1, -1, -1)
        return x + pos_embed

    def scratch_forward(self, features: List[torch.Tensor]) -> torch.Tensor:
        """
        Forward pass through the fusion blocks.

        Adaptive to any number of input features (n = len(features)).
        Requires that refinenet1 … refinenet{n} and layer1_rn … layer{n}_rn
        have been created in __init__ with matching n.

        Args:
            features (List[Tensor]): List of feature maps, ordered finest-first.

        Returns:
            Tensor: Fused feature map.
        """
        n = len(features)

        # Project each scale through its scratch conv.
        layer_rns = [
            getattr(self.scratch, f'layer{i + 1}_rn')(features[i])
            for i in range(n)
        ]

        # Coarsest refinenet (index n, no residual connection).
        out = getattr(self.scratch, f'refinenet{n}')(
            layer_rns[n - 1],
            size=layer_rns[n - 2].shape[2:] if n >= 2 else None,
        )
        del layer_rns[n - 1], features[n - 1]

        # Middle refinenets: refinenet{n-1} down to refinenet2.
        for i in range(n - 2, 0, -1):
            out = getattr(self.scratch, f'refinenet{i + 1}')(
                out, layer_rns[i], size=layer_rns[i - 1].shape[2:]
            )
            del layer_rns[i], features[i]

        # Finest refinenet: refinenet1.
        out = self.scratch.refinenet1(out, layer_rns[0])
        del layer_rns[0], features[0]

        out = self.scratch.output_conv1(out)
        # print(f"[DEBUG] : DPTHead output after head conv1, out.shape={out.shape}") # (BN, D, H/2, W/2)
        return out

    def forward_for_upscaler(
        self,
        hidden_states: List[torch.Tensor],
        imgs: torch.Tensor,
        img_shape: Tuple[int, int],
    ) -> torch.Tensor:
        """
        Upscaler-compatible forward for RelationDecoder.

        Selects decoder hidden states at `intermediate_layer_idx` levels, projects
        each into a spatial feature map, fuses them with the DPT refinenet blocks,
        and bilinearly upsamples to the original image resolution.

        Args:
            hidden_states: one tensor per decoder block, each (B*N, hf*wf, C).
            imgs: (B*N, 3, H, W) — kept for future pos-embed use.
            img_shape: (H, W) of the original image.

        Returns:
            (B*N, features, H, W)
        """
        H, W = img_shape
        BN = hidden_states[0].shape[0]
        patch_h, patch_w = H // self.patch_size, W // self.patch_size

        out = []
        for dpt_idx, layer_idx in enumerate(self.intermediate_layer_idx):
            x = hidden_states[layer_idx]                                       # (BN, P, C)
            x = self.norm(x)
            x = x.permute(0, 2, 1).reshape(BN, -1, patch_h, patch_w)         # (BN, C, ph, pw)
            x = self.projects[dpt_idx](x)
            if self.pos_embed:
                x = self._apply_pos_embed(x, W, H)
            x = self.resize_layers[dpt_idx](x)
            # print(f"[DEBUG] : dpt_idx={dpt_idx}, layer_idx={layer_idx}, x.shape={x.shape}, hidden-states[{layer_idx}].shape={hidden_states[layer_idx].shape}")
            # [15:51:34.882855] [DEBUG] : dpt_idx=0, layer_idx=4, x.shape=torch.Size([10, 96, 96, 148]), hidden-states[4].shape=torch.Size([10, 888, 384])
            # [15:51:34.898507] [DEBUG] : dpt_idx=1, layer_idx=7, x.shape=torch.Size([10, 192, 48, 74]), hidden-states[7].shape=torch.Size([10, 888, 384])
            # [15:51:34.904417] [DEBUG] : dpt_idx=2, layer_idx=10, x.shape=torch.Size([10, 384, 24, 37]), hidden-states[10].shape=torch.Size([10, 888, 384])
            # [15:51:34.906205] [DEBUG] : dpt_idx=3, layer_idx=-1, x.shape=torch.Size([10, 384, 24, 37]), hidden-states[-1].shape=torch.Size([10, 888, 384])
            out.append(x)

        out = self.scratch_forward(out)                                        # (BN, features, ph, pw) ~= (BN, D, H/2, W/2)
        out = custom_interpolate(out, (H, W), mode="bilinear", align_corners=True)  # (BN, features, H, W)

        # print(f"[DEBUG] : DPTHead output before head activation, out.shape={out.shape}", self.feature_only) # [BN, D, H, W]
        if not self.feature_only:
            from .head_act import activate_head
            out = self.scratch.output_conv2(out)
            out, _ = activate_head(out, activation=self.activation,
                                   conf_activation=self.conf_activation)
        return out


################################################################################
# Modules
################################################################################


def _make_fusion_block(features: int, size: int = None, has_residual: bool = True, groups: int = 1) -> nn.Module:
    return FeatureFusionBlock(
        features,
        nn.ReLU(inplace=True),
        deconv=False,
        bn=False,
        expand=False,
        align_corners=True,
        size=size,
        has_residual=has_residual,
        groups=groups,
    )


def _make_scratch(in_shape: List[int], out_shape: int, groups: int = 1, expand: bool = False) -> nn.Module:
    scratch = nn.Module()
    for i, ch in enumerate(in_shape):
        out_ch = out_shape * (2 ** i if expand else 1)
        setattr(
            scratch,
            f'layer{i + 1}_rn',
            nn.Conv2d(ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False, groups=groups),
        )
    return scratch


class ResidualConvUnit(nn.Module):
    """Residual convolution module."""

    def __init__(self, features, activation, bn, groups=1):
        """Init.

        Args:
            features (int): number of features
        """
        super().__init__()

        self.bn = bn
        self.groups = groups
        self.conv1 = nn.Conv2d(features, features, kernel_size=3, stride=1, padding=1, bias=True, groups=self.groups)
        self.conv2 = nn.Conv2d(features, features, kernel_size=3, stride=1, padding=1, bias=True, groups=self.groups)

        self.norm1 = None
        self.norm2 = None

        self.activation = activation
        self.skip_add = nn.quantized.FloatFunctional()

    def forward(self, x):
        """Forward pass.

        Args:
            x (tensor): input

        Returns:
            tensor: output
        """

        out = self.activation(x)
        out = self.conv1(out)
        if self.norm1 is not None:
            out = self.norm1(out)

        out = self.activation(out)
        out = self.conv2(out)
        if self.norm2 is not None:
            out = self.norm2(out)

        return self.skip_add.add(out, x)


class FeatureFusionBlock(nn.Module):
    """Feature fusion block."""

    def __init__(
        self,
        features,
        activation,
        deconv=False,
        bn=False,
        expand=False,
        align_corners=True,
        size=None,
        has_residual=True,
        groups=1,
    ):
        """Init.

        Args:
            features (int): number of features
        """
        super(FeatureFusionBlock, self).__init__()

        self.deconv = deconv
        self.align_corners = align_corners
        self.groups = groups
        self.expand = expand
        out_features = features
        if self.expand == True:
            out_features = features // 2

        self.out_conv = nn.Conv2d(
            features, out_features, kernel_size=1, stride=1, padding=0, bias=True, groups=self.groups
        )

        if has_residual:
            self.resConfUnit1 = ResidualConvUnit(features, activation, bn, groups=self.groups)

        self.has_residual = has_residual
        self.resConfUnit2 = ResidualConvUnit(features, activation, bn, groups=self.groups)

        self.skip_add = nn.quantized.FloatFunctional()
        self.size = size

    def forward(self, *xs, size=None):
        """Forward pass.

        Returns:
            tensor: output
        """
        output = xs[0]

        if self.has_residual:
            res = self.resConfUnit1(xs[1])
            output = self.skip_add.add(output, res)

        output = self.resConfUnit2(output)

        if (size is None) and (self.size is None):
            modifier = {"scale_factor": 2}
        elif size is None:
            modifier = {"size": self.size}
        else:
            modifier = {"size": size}

        output = custom_interpolate(output, **modifier, mode="bilinear", align_corners=self.align_corners)
        output = self.out_conv(output)

        return output


def custom_interpolate(
    x: torch.Tensor,
    size: Tuple[int, int] = None,
    scale_factor: float = None,
    mode: str = "bilinear",
    align_corners: bool = True,
) -> torch.Tensor:
    """
    Custom interpolate to avoid INT_MAX issues in nn.functional.interpolate.
    """
    if size is None:
        size = (int(x.shape[-2] * scale_factor), int(x.shape[-1] * scale_factor))

    INT_MAX = 1610612736

    input_elements = size[0] * size[1] * x.shape[0] * x.shape[1]

    if input_elements > INT_MAX:
        chunks = torch.chunk(x, chunks=(input_elements // INT_MAX) + 1, dim=0)
        interpolated_chunks = [
            nn.functional.interpolate(chunk, size=size, mode=mode, align_corners=align_corners) for chunk in chunks
        ]
        x = torch.cat(interpolated_chunks, dim=0)
        return x.contiguous()
    else:
        return nn.functional.interpolate(x, size=size, mode=mode, align_corners=align_corners)